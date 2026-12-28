"""Nhận xét 9: môi trường theo từng nhiệm vụ, theo BD và theo mùa → results/ENV.md.

Biến thể (cùng công thức r1_wd, seed 42/43/44): CERES đầy đủ, bỏ môi trường, chỉ 7 biến vật lý + cờ thiếu (bỏ giờ
trong ngày), chỉ giờ trong ngày (bỏ 7 biến vật lý + cờ thiếu), môi trường bị tráo theo ngày, và các cách đưa môi
trường vào khác (FiLM không cổng, concat, gated, view thứ năm).
Mọi hiệu là biến thể − CERES đầy đủ trên CÙNG seed và CÙNG đoạn test. Báo: trung bình qua seed của (trung bình 10
đoạn) ± độ lệch chuẩn qua seed (số seed biến thể hơn CERES). Theo mùa: hiệu theo từng đoạn test (≈ 27,6 ngày), gộp
seed, kèm ngày và nhiệt độ không khí / ánh sáng trung bình của đoạn.

    python tools/env_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from evaluation.metrics import survival
from report import Truth, part_steps, test_blocks

R = C.RESULTS_DIR
SEEDS = (42, 43, 44, 45, 46)
B_START = pd.Timestamp("2025-01-01 00:00")                     # bước 0 của khối B, giờ Việt Nam (UTC+7)
VARIANTS = [("CERES (FiLM có cổng, 10 biến)", "reg_r1_wd"), ("bỏ môi trường", "abl_no_env_r1"),
            ("chỉ 7 biến vật lý + cờ thiếu", "cdc_phys_only"), ("chỉ giờ trong ngày", "cdc_time_only"),
            ("môi trường bị tráo theo ngày", "cdc_shuffled"), ("FiLM không cổng", "cdc_film"),
            ("nối [h ‖ e]", "cdc_concat"), ("cổng phụ thuộc đầu vào", "cdc_gated"), ("view thứ năm", "cdc_view")]
BD = "battery_drain"
# (khoá, tên, nhỏ hơn là tốt)
KEYS = [("macro_f1", "T1 macro-F1", False), ("binary_pr_auc", "T1 PR-AUC", False), ("episode_f1", "T2 F1 đợt", False),
        ("c_index", "T3 C-index", False), ("ibs", "T3 IBS", True), ("mae_median", "T3 MAE (bước)", True),
        (f"f1_{BD}", "BD: F1 nút", False), (f"ep_f1_{BD}", "BD: F1 đợt", False),
        ("bd_c_index", "BD: C-index", False), ("bd_mae", "BD: MAE (bước)", True)]
_TR = {}


def run_name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_s{seed}"


def blocks_of(base: str, seed: int) -> list[dict] | None:
    n = run_name(base, seed)
    f = R / n / "report.json"
    if not f.exists():
        return None
    rows = [dict(r) for r in json.loads(f.read_text())["test_blocks"]]
    z = np.load(R / n / "pred_test.npz")
    if "surv" in z.files:                                        # T3 riêng các nút–bước BD
        trB = _TR.setdefault("B", Truth("B"))
        t, nn, sv = z["t_anom"], z["n_anom"], z["surv"].astype(np.float32)
        y = trB.y[t, nn]
        for r, b in zip(rows, test_blocks(part_steps(trB, "test"))):
            m = (y == C.CLASSES.index(BD)) & np.isin(t, b)
            s = survival(sv[m], trB.t_rem[t[m], nn[m]].astype(np.int64), trB.cens[t[m], nn[m]])
            r["bd_c_index"], r["bd_mae"] = s["c_index"], s["mae_median"]
    return rows


def segment_info() -> list[str]:
    trB = _TR.setdefault("B", Truth("B"))
    x_env = np.load(C.CACHE_DIR / "B" / "x_env.npy", mmap_mode="r")
    ia, il = C.ENV.index("air_temperature"), C.ENV.index("light")
    out = []
    for b in test_blocks(part_steps(trB, "test")):
        d0 = (B_START + pd.Timedelta(minutes=5 * int(b[0]))).strftime("%d/%m")
        d1 = (B_START + pd.Timedelta(minutes=5 * int(b[-1]))).strftime("%d/%m")
        e = np.asarray(x_env[b[0]:b[-1] + 1:12])
        out.append(f"{d0}–{d1} ({np.nanmean(e[..., ia]):.1f} °C, ánh sáng {np.nanmean(e[..., il]):.0f})")
    return out


def main() -> None:
    data = {(base, s): blocks_of(base, s) for _, base in VARIANTS for s in SEEDS}
    ref = VARIANTS[0][1]
    seeds_ok = lambda base: [s for s in SEEDS if data[(base, s)] and data[(ref, s)]]
    md = ["# Nhận xét 9 — môi trường theo nhiệm vụ, theo BD và theo mùa (test khối B)\n\n",
          "Mỗi ô ở bảng 1: trung bình qua seed của (trung bình 10 đoạn) ± độ lệch chuẩn qua seed. Bảng 2: biến thể − "
          "CERES đầy đủ trên cùng seed, trung bình ± độ lệch chuẩn qua seed (số seed biến thể TỐT hơn CERES). "
          "BD = battery drain; T3 của BD tính trên các nút–bước BD thật bằng head nguyên nhân thật.\n",
          "\n## 1. Giá trị\n\n| Biến thể | số seed | " + " | ".join(k[1] for k in KEYS) + " |\n|---|---|"
          + "---|" * len(KEYS) + "\n"]
    for lab, base in VARIANTS:
        ss = [s for s in SEEDS if data[(base, s)]]
        cells = []
        for k, _, _ in KEYS:
            v = np.array([np.nanmean([r.get(k, np.nan) for r in data[(base, s)]]) for s in ss])
            cells.append("—" if not len(v) or np.isnan(v).all() else
                         f"{np.nanmean(v):.3f}" + (f" ± {np.nanstd(v, ddof=1):.3f}" if len(v) > 1 else ""))
        md.append(f"| {lab} | {len(ss)} | " + " | ".join(cells) + " |\n")
    md.append("\n## 2. Hiệu ghép cặp: biến thể − CERES đầy đủ\n\n| Biến thể | số seed | "
              + " | ".join(k[1] for k in KEYS) + " |\n|---|---|" + "---|" * len(KEYS) + "\n")
    for lab, base in VARIANTS[1:]:
        ss = seeds_ok(base)
        cells = []
        for k, _, lower in KEYS:
            d = np.array([np.nanmean([a.get(k, np.nan) - b.get(k, np.nan) for a, b in zip(data[(base, s)], data[(ref, s)])])
                          for s in ss])
            if not len(d) or np.isnan(d).all():
                cells.append("—")
                continue
            better = int(((d < 0) if lower else (d > 0)).sum())
            cells.append(f"{d.mean():+.3f}" + (f" ± {d.std(ddof=1):.3f}" if len(d) > 1 else "") + f" ({better}/{len(d)})")
        md.append(f"| {lab} | {len(ss)} | " + " | ".join(cells) + " |\n")
    info = segment_info()
    for k, name, lower in [("macro_f1", "T1 macro-F1", False), (f"f1_{BD}", "BD: F1 nút", False),
                           ("mae_median", "T3 MAE (bước)", True), ("bd_mae", "BD: MAE (bước)", True)]:
        md.append(f"\n## 3. Theo mùa — {name}: biến thể − CERES theo từng đoạn test (trung bình qua seed)\n\n| Đoạn | "
                  + " | ".join(lab for lab, _ in VARIANTS[1:5]) + " |\n|---|" + "---|" * 4 + "\n")
        for i, seg in enumerate(info):
            cells = []
            for _, base in VARIANTS[1:5]:
                ss = seeds_ok(base)
                d = [data[(base, s)][i].get(k, np.nan) - data[(ref, s)][i].get(k, np.nan) for s in ss]
                cells.append("—" if not ss else f"{np.nanmean(d):+.3f}")
            md.append(f"| {i + 1}: {seg} | " + " | ".join(cells) + " |\n")
    (R / "ENV.md").write_text("".join(md))
    print("→ results/ENV.md")


if __name__ == "__main__":
    main()
