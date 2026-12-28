"""Học trước bộ tự mã hoá LSTM xếp chồng của HiFiNet (tầng 1, bước "pre-trained … to minimize reconstruction loss"
của bài gốc) trên cửa sổ w bước của TỪNG nút, train khối A; chọn epoch theo MSE tái dựng trên val khối A.
Không dùng nhãn. Ghi results/<name>/sae.pt (khoá "sae.*" khớp HiFiNet) → train.py --model hifinet --init-weights.

    python baselines/hifinet_pretrain.py --name hifinet_pre_w94_s42 --w 94 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C  # noqa: E402
from data.dataset import WindowData  # noqa: E402
from models.baselines.hifinet import LSTMSAE  # noqa: E402


def seqs(data: WindowData, starts) -> torch.Tensor:
    b = data.batch(starts, length=1)
    x = torch.cat([b["x_net"], b["x_env"]], -1)                  # (B, w, N, F)
    return x.permute(0, 2, 1, 3).reshape(-1, x.shape[1], x.shape[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--w", type=int, default=94)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=500, help="số batch mỗi epoch")
    ap.add_argument("--batch", type=int, default=32, help="số cửa sổ mỗi batch (× 40 nút chuỗi)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = WindowData("A", context=args.w, out_steps=1, device="cuda")
    in_dim = data.x_net.shape[-1] + data.x_env.shape[-1]
    sae = LSTMSAE(in_dim).cuda()
    opt = torch.optim.AdamW(sae.parameters(), lr=1e-3, weight_decay=1e-4)
    tr, va = data.window_starts("train"), data.window_starts("val")
    va = rng.choice(va, size=min(len(va), 2000), replace=False)
    best, hist = float("inf"), []
    for ep in range(args.epochs):
        sae.train()
        tic, run = time.time(), []
        for _ in range(args.steps):
            x = seqs(data, rng.choice(tr, size=args.batch))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec = sae.reconstruct(sae.encode(x), args.w)
            loss = F.mse_loss(rec.float(), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 5.0)
            opt.step()
            run.append(loss.item())
        sae.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vl = float(np.mean([F.mse_loss(sae.reconstruct(sae.encode(x := seqs(data, va[i:i + 64])), args.w).float(),
                                           x).item() for i in range(0, len(va), 64)]))
        row = dict(epoch=ep, train_mse=float(np.mean(run)), val_mse=vl, sec=time.time() - tic)
        hist.append(row)
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if vl < best:
            best = vl
            torch.save({f"sae.{k}": v for k, v in sae.state_dict().items()}, out / "sae.pt")
    (out / "history.json").write_text(json.dumps(dict(args=vars(args), hist=hist), indent=1))
    print(f"[{args.name}] xong — MSE val tốt nhất {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
