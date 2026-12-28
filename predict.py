"""Nạp trọng số đã lưu của một lượt chạy học sâu (train.py / train_window.py / train_cl.py) và ghi dự đoán chuẩn
hoá cho một phần: results/<tên>/pred_<phần>.npz với
    t      (S,)          chỉ số bước trong khối
    prob   (S, N, 6)     xác suất trạng thái (float16)
    t_anom, n_anom, surv  đường sống sót của head nguyên nhân THẬT tại các nút–bước bất thường thật (nếu có head)

    python predict.py --name reg_r5_all --part val
    python predict.py --name reg_r5_all --part test      # chỉ ở bước chấm test cuối
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from configs import config as C
from data.dataset import Normalizer, WindowData
from evaluation.runner import predict_part, surv_at_truth
from models.factory import DENSE_MODELS, build


def load_model(name: str, dev: str):
    cfg = json.loads((C.RESULTS_DIR / name / "config.json").read_text())
    if cfg["model"] in DENSE_MODELS:
        view_sizes = {k: len(v) for k, v in C.VIEWS.items()}
        m = build(cfg["model"], view_sizes, cfg["flags"], cfg.get("arch_cfg", {}), cfg["train_cfg"])
    else:
        from train_window import build_window
        m = build_window(cfg["model"], cfg["train_cfg"])
    m.load_state_dict(torch.load(C.RESULTS_DIR / name / "model.pt", map_location=dev))
    return m.to(dev).eval(), cfg


_GRAPH_CACHE: dict = {}


def _graph_buffers(block: str) -> dict:
    """Mọi đồ thị cố định dựng từ toạ độ / cây của một khối (A = như lúc huấn luyện, B = khối test)."""
    if block not in _GRAPH_CACHE:
        from data.graph import distance_kernel, scaled_laplacian, static_adjacency, static_parent
        from models.baselines.dcrnn import random_walks
        par = static_parent(block)
        fwd, bwd = random_walks(par, C.N_NODES)
        _GRAPH_CACHE[block] = {"static_adj": torch.as_tensor(static_adjacency(block)),
                               "lap": torch.as_tensor(scaled_laplacian(block)),
                               "adj": torch.as_tensor(distance_kernel(block) > 0),
                               "parent_static": torch.as_tensor(par), "P_fwd": fwd, "P_bwd": bwd}
    return _GRAPH_CACHE[block]


def set_graph(m: torch.nn.Module, block: str) -> None:
    """Khối B có topo KHÁC A (vd. B2 mới "bdoubleprime"): đặt mọi đồ thị cố định của mô hình theo đúng khối đang
    đưa vào — mạng triển khai luôn biết toạ độ nút của nó. Chỉ dùng khi CERES_TEST_GRAPH=B (predict.py: val → A,
    test → B; train_cl.py: mỗi lô theo khối của nó). Không đổi trọng số học được (embedding nút, đồ thị học của
    MTGNN/Lakha giữ theo A).
        static_adj (CERES, GWNet) ← D⁻¹A khoảng cách;  lap (STGCN) ← Laplacian;  adj (HiFiNet) ← lân cận ≤ 25 m;
        P_fwd/P_bwd (DCRNN), parent_static (CERES tĩnh) ← cây thường gặp nhất (A: phần train; B: phần adapt)."""
    new = _graph_buffers(block)
    for mod in m.modules():
        for k, buf in list(mod._buffers.items()):
            if buf is not None and k in new:
                v = new[k]
                assert v.shape == buf.shape, (k, v.shape, buf.shape)
                mod._buffers[k] = v.to(buf.device, buf.dtype)


def use_test_graph(m: torch.nn.Module) -> None:
    set_graph(m, "B")


def adapt_norm(stats: dict) -> Normalizer:
    """Chẩn đoán dịch chuyển hiệp biến (CERES_TEST_NORM=adapt): giữ nguyên phép biến đổi của train A (cột log1p, cắt)
    nhưng thay trung bình / độ lệch chuẩn bằng thống kê phần ADAPT (20 % đầu khối B, KHÔNG dùng nhãn) — tương đương
    hiệu chỉnh lại cảm biến khi triển khai mạng mới. Không phải giao thức chính của bài."""
    from data.dataset import ADAPT, load_block, split_codes
    x = load_block("B")["x_net"]
    rows = np.flatnonzero(split_codes("B", x.shape[0]) == ADAPT)
    v = np.asarray(x[rows[::4]], dtype=np.float64).reshape(-1, x.shape[-1])
    log = np.asarray(stats["log"])
    v = np.where(log, np.log1p(np.clip(v, 0, None)), v)
    mu, sd = np.nanmean(v, 0), np.nanstd(v, 0)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-6), 1.0, sd)
    return Normalizer(dict(stats, mean=np.nan_to_num(mu).tolist(), std=sd.tolist()))


def norm_source(cfg: dict, name: str) -> dict:
    """Thống kê chuẩn hoá luôn là của train khối A (lượt CL kế thừa từ lượt gốc)."""
    if "norm_net" in cfg:
        return cfg
    return json.loads((C.RESULTS_DIR / cfg["init_from"] / "config.json").read_text())


def predict(name: str, part: str, dev: str = "cuda") -> None:
    model, cfg = load_model(name, dev)
    block = "A" if part in ("train", "val") else "B"
    if os.environ.get("CERES_TEST_GRAPH") == "B":               # đặt tường minh (checkpoint CL có thể lưu đồ thị B)
        set_graph(model, block)
    ns = norm_source(cfg, name)
    window = cfg["model"] not in DENSE_MODELS
    data = WindowData(block, context=model.receptive_field, out_steps=1 if window else C.OUT_STEPS, device=dev,
                      norm_net=adapt_norm(ns["norm_net"]) if block == "B" and os.environ.get("CERES_TEST_NORM") == "adapt"
                      else Normalizer(ns["norm_net"]), norm_env=Normalizer(ns["norm_env"]),
                      env_input=cfg.get("flags", {}).get("env_input", "all"),
                      drop_channels=tuple(cfg.get("flags", {}).get("drop_channels", ())))
    if "code_override" in cfg and block == "B":                   # lượt CL: chia adapt / adapt_val / test riêng
        from train_cl import apply_cl_split
        apply_cl_split(data)
    if window:
        from train_window import predict_windows
        pred = predict_windows(model, data, part)
    else:
        pred = predict_part(model, data, part)
    out = dict(t=pred["t"], prob=pred["prob"].astype(np.float16))
    if pred["hazard"] is not None:
        y = data.y.cpu().numpy()[pred["t"]]
        anom, surv = surv_at_truth(pred["hazard"], y)
        ti, ni = np.nonzero(anom)
        out.update(t_anom=pred["t"][ti], n_anom=ni, surv=surv.astype(np.float16))
    np.savez(C.RESULTS_DIR / name / f"pred_{part}.npz", **out)
    print(f"[{name}] pred_{part}: {len(pred['t'])} bước")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, nargs="+")
    ap.add_argument("--part", choices=["val", "test"], required=True)
    args = ap.parse_args()
    for n in args.name:
        predict(n, args.part)


if __name__ == "__main__":
    main()
