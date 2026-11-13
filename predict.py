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


def norm_source(cfg: dict, name: str) -> dict:
    """Thống kê chuẩn hoá luôn là của train khối A (lượt CL kế thừa từ lượt gốc)."""
    if "norm_net" in cfg:
        return cfg
    return json.loads((C.RESULTS_DIR / cfg["init_from"] / "config.json").read_text())


def predict(name: str, part: str, dev: str = "cuda") -> None:
    model, cfg = load_model(name, dev)
    block = "A" if part in ("train", "val") else "B"
    ns = norm_source(cfg, name)
    window = cfg["model"] not in DENSE_MODELS
    data = WindowData(block, context=model.receptive_field, out_steps=1 if window else C.OUT_STEPS, device=dev,
                      norm_net=Normalizer(ns["norm_net"]), norm_env=Normalizer(ns["norm_env"]))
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
