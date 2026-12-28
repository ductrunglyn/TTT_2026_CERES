"""Huấn luyện baseline dạng "cửa sổ → bước cuối" (TimesNet, iTransformer): mỗi mẫu là một nút, 96 bước × 58 biến,
nhãn của bước cuối. Cùng hai head, loss, công thức chống quá khớp, chọn epoch theo loss val như CERES.
Chọn epoch trên val lấy mẫu bước trượt 4 (định trước, để tiết kiệm thời gian); dự đoán cuối (predict.py) dùng bước 1.

    python train_window.py --model timesnet --reg r5_all --name base_timesnet
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from configs import config as C
from data.dataset import TRAIN, WindowData
from evaluation.runner import quick_scores
from models.ceres import perturb_inputs
from models.losses import ceres_loss, class_weights
from train import split_reg

WINDOW_MODELS = ("timesnet", "itransformer", "padcl")
POS_PER_BATCH = 32                       # bước thời gian mỗi batch huấn luyện (× 40 nút = 1.280 mẫu)
PRED_CHUNK = 64                          # bước thời gian mỗi batch suy luận (cố định — TimesNet phụ thuộc batch)


def build_window(name: str, train_cfg: dict) -> torch.nn.Module:
    from models.baselines.tslib import ITransformer, TimesNet
    in_dim = sum(len(v) for v in C.VIEWS.values()) + len(C.ENV)
    if name == "padcl":
        from models.baselines.padcl import PADCL
        m = PADCL(in_dim)
    else:
        m = TimesNet(in_dim) if name == "timesnet" else ITransformer(in_dim)
    m.input_noise, m.feat_drop = train_cfg.get("input_noise", 0.0), train_cfg.get("feat_drop", 0.0)
    m.receptive_field = C.LOOKBACK
    return m


def forward_windows(model, b: dict) -> dict:
    """(B, 96, 40, ·) → mẫu theo nút → đầu ra dạng dày (B, 1, 40, ·) để dùng chung loss / chấm điểm."""
    x_net, x_env = perturb_inputs(model, b["x_net"], b["x_env"])
    B, W, N, _ = x_net.shape
    x = torch.cat([x_net, x_env], -1).permute(0, 2, 1, 3).reshape(B * N, W, -1)
    out = model(x)
    return dict(state=out["state"].view(B, 1, N, -1), hazard=out["hazard"].view(B, 1, N, len(C.CAUSES), C.N_BINS))


@torch.no_grad()
def predict_windows(model, data, part: str, cls_w=None, lambda_surv=1.0, stride: int = 1, keep_hazard=True) -> dict:
    model.eval()
    spans = data.runs(part)
    ts, probs, hazs = [], [], []
    loss_sum, n_tok = 0.0, 0
    for s, e in spans:
        pos = np.arange(s, e, stride)
        for i in range(0, len(pos), PRED_CHUNK):
            b = data.batch(pos[i:i + PRED_CHUNK])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["x_net"].is_cuda):
                out = forward_windows(model, b)
            if cls_w is not None:
                loss, _ = ceres_loss(out, b, cls_w, lambda_surv)
                k = int((b["y"] != C.IGNORE).sum())
                loss_sum, n_tok = loss_sum + float(loss) * k, n_tok + k
            ts.append(pos[i:i + PRED_CHUNK])
            probs.append(torch.softmax(out["state"].float(), -1)[:, 0].cpu().numpy())
            if keep_hazard:
                hazs.append(out["hazard"][:, 0].to(torch.float16).cpu().numpy())
    return dict(spans=spans, t=np.concatenate(ts), prob=np.concatenate(probs),
                hazard=np.concatenate(hazs) if hazs else None, loss=loss_sum / max(n_tok, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=WINDOW_MODELS, required=True)
    ap.add_argument("--reg", choices=list(C.REG_GRID), default="r0_base")
    ap.add_argument("--epochs", type=int, default=C.TRAIN["epochs"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=C.SEED, help="seed huấn luyện (khởi tạo + lấy mẫu)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    out_dir = C.RESULTS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    _, reg_train = split_reg(args.reg, args.model)
    T = {**C.TRAIN, **reg_train}
    epochs, n_batches = (2, 10) if args.smoke else (args.epochs, T["windows_per_epoch"] // T["batch_size"])

    model = build_window(args.model, T).to(dev)
    data = WindowData("A", context=C.LOOKBACK, out_steps=1, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_pos = data.window_starts("train")
    cls_w = class_weights(data.y.cpu().numpy()[data.code == TRAIN]).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    info = dict(model=args.model, reg=args.reg, seed=args.seed, flags={}, lambda_surv=T["lambda_surv"], lambda_state=1.0,
                receptive_field=C.LOOKBACK, n_params=n_par, class_weights=cls_w.tolist(), train_cfg=T,
                pos_per_batch=POS_PER_BATCH, val_select_stride=4, smoke=args.smoke,
                norm_net=data.norm_net.stats, norm_env=data.norm_env.stats)
    (out_dir / "config.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"[{args.name}] {args.model} · tham số {n_par:,} · vị trí train {len(train_pos):,}", flush=True)

    rng = np.random.default_rng(args.seed)
    best, bad, hist = float("inf"), 0, []
    for ep in range(epochs):
        model.train()
        tic, run = time.time(), []
        for _ in range(n_batches):
            b = data.batch(rng.choice(train_pos, size=POS_PER_BATCH, replace=True))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = forward_windows(model, b)
            loss, parts = ceres_loss(out, b, cls_w, T["lambda_surv"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            opt.step()
            run.append([loss.item(), parts["state"], parts["surv"]])
        sched.step()
        pred = predict_windows(model, data, "val", cls_w, T["lambda_surv"], stride=4)
        q = quick_scores(pred, data)
        tr = np.mean(run, 0)
        row = dict(epoch=ep, train_loss=tr[0], train_state=tr[1], train_surv=tr[2],
                   **{f"val_{k}": v for k, v in q.items()}, sec=time.time() - tic)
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
