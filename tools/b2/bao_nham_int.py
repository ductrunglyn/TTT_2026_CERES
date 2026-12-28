"""Báo nhầm NHIỄU (INT) theo nút trên test của B, B2, B3: tỉ lệ nút–bước bị gán INT khi nhãn thật không phải INT,
và tương quan Spearman (qua 40 nút) của tỉ lệ đó với tần suất INT theo nút ở khối A và ở chính khối test.
Trung bình qua 5 seed ± độ lệch chuẩn qua seed (ddof = 1), như quy ước của bài. Dùng để kiểm tra mô hình có "nhớ" nút nào hay bị nhiễu ở A hay không.

    python tools/b2/bao_nham_int.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
INT = 2
BLOCKS = (("B", "cache/B", "results"), ("B2", "cache_B2moi/B", "results_B2moi"), ("B3", "cache_B3/B", "results_B3"))
MODELS = (("CERES", "reg_r1_wd"), ("CERES bỏ support thích nghi", "abl_no_adaptive_r1"),
          ("Graph WaveNet", "base_gwnet_r1"), ("HiFiNet", "base_hifinet_r1"),
          ("Lakha và cộng sự", "base_lakha_r1"))


def main() -> None:
    fA = (np.load(ROOT / "cache/A/y.npy") == INT).mean(0)
    print("| Khối | ρ(tần suất INT theo nút: khối, A) | Mô hình | tỉ lệ nút–bước báo nhầm INT | ρ(báo nhầm, INT ở A) "
          "| ρ(báo nhầm, INT thật của khối) |")
    print("|---|---|---|---|---|---|")
    for blk, cache, res in BLOCKS:
        y = np.load(ROOT / cache / "y.npy")
        fT = (y == INT).mean(0)
        for lab, base in MODELS:
            rows = []
            for s in (42, 43, 44, 45, 46):
                f = ROOT / res / (base if s == 42 else f"{base}_s{s}") / "pred_test.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                pred, yt = d["prob"].argmax(-1), y[d["t"]]
                fa = ((pred == INT) & (yt != INT) & (yt >= 0)).mean(0)
                rows.append((fa.mean(), spearmanr(fa, fA).statistic, spearmanr(fa, fT).statistic))
            if not rows:
                continue
            r, sd = np.array(rows).mean(0), np.array(rows).std(0, ddof=1)
            print(f"| {blk} | {spearmanr(fT, fA).statistic:+.2f} | {lab} | {100 * r[0]:.2f} ± {100 * sd[0]:.2f} % "
                  f"| {r[1]:+.2f} ± {sd[1]:.2f} | {r[2]:+.2f} ± {sd[2]:.2f} |".replace(".", ","))


if __name__ == "__main__":
    main()
