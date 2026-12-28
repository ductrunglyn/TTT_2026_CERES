"""Huấn luyện mô hình dự đoán dày (CERES và baseline nhóm 1 / MS-TCN) trên khối A, chọn epoch theo loss val,
lưu trọng số tốt nhất. KHÔNG chạm khối B (test chấm sau, ở report.py).

    python train.py --model ceres --reg r0_base --name ceres_r0
    python train.py --model ceres --reg r5_all --no-routing --name abl_no_routing
    python train.py --model mtgnn --reg r5_all --name base_mtgnn
    python train.py --model ceres --name smoke --smoke
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from configs import config as C
from data.dataset import TRAIN, WindowData
from evaluation.runner import predict_part, quick_scores
from models.factory import DENSE_MODELS, build
from models.losses import ceres_loss, class_weights

ARCH_KEYS = set(C.MODEL)                # khoá thuộc kiến trúc CERES; còn lại là khoá huấn luyện
BASELINE_ARCH_KEYS = {"lakha_h", "hifinet_w"}


def split_reg(reg: str, model: str) -> tuple[dict, dict]:
    """Cấu hình chống quá khớp → (sửa kiến trúc CERES, sửa huấn luyện). Baseline chỉ nhận phần huấn luyện
    (weight decay, nhiễu, dropout đầu vào); dropout / số kênh của baseline giữ theo bài gốc."""
    r = C.REG_GRID[reg]
    arch = {k: v for k, v in r.items() if k in ARCH_KEYS} if model == "ceres" else {}
    return arch, {k: v for k, v in r.items() if k not in ARCH_KEYS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=DENSE_MODELS, default="ceres")
    ap.add_argument("--reg", choices=list(C.REG_GRID), default="r0_base")
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--no-routing", action="store_true")
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--fusion", choices=["attention", "mean", "concat"], default="attention")
    ap.add_argument("--routing-mode", choices=["dynamic", "static", "undirected", "undirected2", "unweighted"], default="dynamic")
    ap.add_argument("--env-mode", choices=["film_gate", "film", "concat", "gated", "view"], default="film_gate",
                    help="cách đưa môi trường vào (cắt bỏ cơ chế môi trường)")
    ap.add_argument("--env-input", choices=["all", "time_only", "phys_only", "shuffled"], default="all",
                    help="đối chứng đầu vào môi trường (data/dataset.py: env_view)")
    ap.add_argument("--seed", type=int, default=C.SEED, help="seed huấn luyện (khởi tạo + lấy mẫu cửa sổ)")
    ap.add_argument("--skip-mode", choices=["gwnet", "post"], default="gwnet",
                    help="phản biện M13: post = nhánh skip lấy sau tích chập đồ thị (lớp cuối tới được đầu ra)")
    ap.add_argument("--drop-channels", nargs="*", default=[], help="phản biện M11: kênh mạng bị bỏ (đặt về trung bình)")
    ap.add_argument("--norm-variant", choices=["default", "nolog", "noclip", "nolog_noclip"], default="default",
                    help="phản biện m6: biến thể chuẩn hoá")
    ap.add_argument("--holdout-cause", choices=list(C.CAUSES), default=None,
                    help="phản biện M9 (open-set): nguyên nhân bị che khỏi khối A (train + val), chỉ gặp ở test")
    ap.add_argument("--arch", nargs="*", default=[], help="sửa kiến trúc dạng khoá=giá_trị (vd. residual_channels=72), "
                    "áp cho cả CERES lẫn Graph WaveNet — dùng cho đối chứng cùng số tham số (TN2)")
    ap.add_argument("--lambda-surv", type=float, default=C.TRAIN["lambda_surv"])
    ap.add_argument("--lambda-state", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=C.TRAIN["epochs"])
    ap.add_argument("--out-steps", type=int, default=C.OUT_STEPS,
                    help="số bước có dự đoán mỗi cửa sổ huấn luyện; số cửa sổ / epoch nhân C.OUT_STEPS / out_steps để giữ "
                         "nguyên số token học (dùng cho DCRNN cho vừa bộ nhớ)")
    ap.add_argument("--init-weights", default=None,
                    help="nạp trước trọng số (khớp theo tên, strict=False), vd. bộ tự mã hoá HiFiNet đã học trước")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = C.RESULTS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    arch_cfg, reg_train = split_reg(args.reg, args.model)
    for kv in args.arch:
        k, v = kv.split("=")
        if k in BASELINE_ARCH_KEYS:                              # siêu tham số của baseline mới (M15 iii)
            arch_cfg[k] = int(v)
            continue
        assert k in ARCH_KEYS, k
        arch_cfg[k] = type(C.MODEL[k])(v)
    T = {**C.TRAIN, **reg_train}
    if args.model == "mstcn":
        args.lambda_surv = 0.0                                   # MS-TCN đơn nhiệm: không có head hazard
    epochs, per_epoch = (2, 160) if args.smoke else (args.epochs, T["windows_per_epoch"] * C.OUT_STEPS // args.out_steps)
    flags = dict(no_env=args.no_env, no_routing=args.no_routing, no_adaptive=args.no_adaptive,
                 no_static=args.no_static, fusion=args.fusion, routing_mode=args.routing_mode,
                 env_mode=args.env_mode, env_input=args.env_input, skip_mode=args.skip_mode,
                 drop_channels=args.drop_channels, norm_variant=args.norm_variant, holdout_cause=args.holdout_cause)

    view_sizes = {k: len(v) for k, v in C.VIEWS.items()}
    model = build(args.model, view_sizes, flags, arch_cfg, T).to(dev)
    if args.init_weights:
        sd = torch.load(args.init_weights, map_location=dev)
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[{args.name}] nạp {len(sd) - len(unexp)} tensor từ {args.init_weights}", flush=True)
    rf = model.receptive_field
    data = WindowData("A", context=rf, out_steps=args.out_steps, device=dev, env_input=args.env_input,
                      drop_channels=tuple(args.drop_channels), norm_variant=args.norm_variant)
    if args.holdout_cause:                                       # che nguyên nhân này ở mọi bước khối A
        data.y[data.y == C.CLASSES.index(args.holdout_cause)] = C.IGNORE
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_starts = data.window_starts("train")
    cls_w = class_weights(data.y.cpu().numpy()[data.code == TRAIN]).to(dev)

    n_par = sum(p.numel() for p in model.parameters())
    info = dict(model=args.model, reg=args.reg, seed=args.seed, flags=flags, lambda_surv=args.lambda_surv,
                lambda_state=args.lambda_state, init_weights=args.init_weights, receptive_field=rf, n_params=n_par, out_steps=args.out_steps,
                n_train_windows=len(train_starts), class_weights=cls_w.tolist(), arch_cfg=arch_cfg, train_cfg=T,
                norm_net=data.norm_net.stats, norm_env=data.norm_env.stats, smoke=args.smoke)
    (out_dir / "config.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"[{args.name}] {args.model} · tham số {n_par:,} · trường nhìn {rf} · cửa sổ train {len(train_starts):,}",
          flush=True)

    rng = np.random.default_rng(args.seed)
    best, bad, hist = float("inf"), 0, []
    for ep in range(epochs):
        model.train()
        tic, run = time.time(), []
        starts = rng.choice(train_starts, size=per_epoch, replace=True)
        for i in range(0, per_epoch, T["batch_size"]):
            b = data.batch(starts[i:i + T["batch_size"]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(b["x_net"], b["x_env"], b["parent"])
            loss, parts = ceres_loss(out, b, cls_w, args.lambda_surv, args.lambda_state)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            opt.step()
            run.append([loss.item(), parts["state"], parts["surv"]])
        sched.step()
        pred = predict_part(model, data, "val", cls_w, args.lambda_surv, args.lambda_state)
        q = quick_scores(pred, data)
        tr = np.mean(run, 0)
        row = dict(epoch=ep, train_loss=tr[0], train_state=tr[1], train_surv=tr[2],
                   **{f"val_{k}": v for k, v in q.items()}, sec=time.time() - tic)
        if hasattr(model, "env_gate"):
            row["env_gate"] = model.env_gate()
        hist.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if q["loss"] < best:
            best, bad = q["loss"], 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad += 1
            if bad >= T["patience"]:
                break
        (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    b = min(hist, key=lambda r: r["val_loss"])
    (out_dir / "best.json").write_text(json.dumps(b, indent=1))
    print(f"[{args.name}] xong — epoch tốt nhất {b['epoch']} · loss val {b['val_loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
