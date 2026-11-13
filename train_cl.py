"""Thí nghiệm continual learning: khối A (PHY LR-WPAN đã vá) → khối B (PHY gốc).

Xuất phát từ trọng số CERES đã chọn trên val A. Dữ liệu thích nghi = 20 % đầu khối B, chia tiếp: 85 % đầu học,
vùng đệm 168 bước, 15 % cuối làm val thích nghi (chọn epoch). Test = 80 % cuối khối B (chung với mọi kết quả).
"Không thích nghi" (zero-shot) chính là lượt CERES gốc trên test — không cần chạy lại.

Phương pháp:
  finetune — học thẳng trên dữ liệu thích nghi.
  ewc      — + λ/2 · Σ F_i (θ_i − θ*_i)², F = Fisher đường chéo ước lượng trên train A (Kirkpatrick et al., 2017).
  replay   — mỗi batch nửa cửa sổ thích nghi, nửa cửa sổ train A.
Mức quên đo trên val A (predict.py --part val với lượt CL).

    python train_cl.py --init reg_r5_all --method ewc --ewc-lambda 100 --name cl_ewc_100
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from configs import config as C
from data.dataset import ADAPT, ADAPT_VAL, PURGE_CODE, TRAIN, Normalizer, WindowData
from evaluation.runner import predict_part, quick_scores
from models.losses import ceres_loss
from predict import load_model

ADAPT_VAL_FRAC = 0.15
CL_TRAIN = dict(lr=1e-4, epochs=20, windows_per_epoch=1000, patience=5, batch_size=16, fisher_batches=100)


def apply_cl_split(data: WindowData) -> None:
    """Trong phần adapt của khối B: 85 % đầu = adapt (học), vùng đệm, 15 % cuối = adapt_val."""
    idx = np.flatnonzero(data.code == ADAPT)
    cut = idx[0] + int(len(idx) * (1 - ADAPT_VAL_FRAC))
    data.code[cut:idx[-1] + 1] = ADAPT_VAL
    data.code[cut:cut + C.PURGE] = PURGE_CODE


def fisher_diag(model, dataA: WindowData, cls_w, lam_surv: float, n_batches: int, rng) -> dict:
    model.eval()                                                  # BatchNorm cố định khi ước lượng Fisher
    F = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    starts = dataA.window_starts("train")
    for _ in range(n_batches):
        b = dataA.batch(rng.choice(starts, CL_TRAIN["batch_size"]))
        model.zero_grad(set_to_none=True)
        out = model(b["x_net"], b["x_env"], b["parent"])
        loss, _ = ceres_loss(out, b, cls_w, lam_surv)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                F[n] += p.grad.detach() ** 2 / n_batches
    return F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--method", choices=["finetune", "ewc", "replay"], required=True)
    ap.add_argument("--ewc-lambda", type=float, default=0.0)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    dev = "cuda"
    out_dir = C.RESULTS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg0 = load_model(args.init, dev)
    rf = model.receptive_field
    norms = dict(norm_net=Normalizer(cfg0["norm_net"]), norm_env=Normalizer(cfg0["norm_env"]))
    dataA = WindowData("A", rf, C.OUT_STEPS, dev, **norms)
    dataB = WindowData("B", rf, C.OUT_STEPS, dev, **norms)
    apply_cl_split(dataB)
    cls_w = torch.as_tensor(cfg0["class_weights"], device=dev)
    lam_surv, lam_state = cfg0["lambda_surv"], cfg0["lambda_state"]

    theta_star = {n: p.detach().clone() for n, p in model.named_parameters()}
    F = fisher_diag(model, dataA, cls_w, lam_surv, CL_TRAIN["fisher_batches"], rng) if args.method == "ewc" else None

    cfg = {k: cfg0[k] for k in ("model", "reg", "flags", "lambda_surv", "lambda_state", "receptive_field",
                                "class_weights", "arch_cfg", "train_cfg")}
    cfg.update(init_from=args.init, cl_method=args.method, ewc_lambda=args.ewc_lambda, cl_train=CL_TRAIN,
               code_override=True, adapt_val_frac=ADAPT_VAL_FRAC)
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    opt = torch.optim.AdamW(model.parameters(), lr=CL_TRAIN["lr"], weight_decay=cfg0["train_cfg"]["weight_decay"])
    ad_starts, a_starts = dataB.window_starts("adapt"), dataA.window_starts("train")
    bs = CL_TRAIN["batch_size"]
    best, bad, hist = np.inf, 0, []
    for ep in range(CL_TRAIN["epochs"]):
        model.train()
        tic, run = time.time(), []
        for _ in range(CL_TRAIN["windows_per_epoch"] // bs):
            if args.method == "replay":
                batches = [dataB.batch(rng.choice(ad_starts, bs // 2)), dataA.batch(rng.choice(a_starts, bs // 2))]
            else:
                batches = [dataB.batch(rng.choice(ad_starts, bs))]
            loss = 0.0
            for b in batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b["x_net"], b["x_env"], b["parent"])
                loss = loss + ceres_loss(out, b, cls_w, lam_surv, lam_state)[0] / len(batches)
            if F is not None:
                loss = loss + args.ewc_lambda / 2 * sum((F[n] * (p - theta_star[n]) ** 2).sum()
                                                        for n, p in model.named_parameters() if n in F)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg0["train_cfg"]["grad_clip"])
            opt.step()
            run.append(loss.item())
        q = quick_scores(predict_part(model, dataB, "adapt_val", cls_w, lam_surv, lam_state, keep_hazard=True), dataB)
        row = dict(epoch=ep, train_loss=float(np.mean(run)), **{f"adapt_val_{k}": v for k, v in q.items()},
                   sec=time.time() - tic)
        hist.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if q["loss"] < best:
            best, bad = q["loss"], 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad += 1
            if bad >= CL_TRAIN["patience"]:
                break
    model.load_state_dict(torch.load(out_dir / "model.pt"))
    qa = quick_scores(predict_part(model, dataA, "val", cls_w, lam_surv, lam_state), dataA)
    b = min(hist, key=lambda r: r["adapt_val_loss"])
    b.update({f"A_val_{k}": v for k, v in qa.items()})
    b["select_score"] = (b["adapt_val_loss"] + qa["loss"]) / 2   # chọn λ của EWC: cân bằng dẻo / ổn định
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    (out_dir / "best.json").write_text(json.dumps(b, indent=1))
    print(f"[{args.name}] xong — epoch {b['epoch']} · loss adapt_val {b['adapt_val_loss']:.4f} · loss val A {qa['loss']:.4f}")


if __name__ == "__main__":
    main()
