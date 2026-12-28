"""Bảng thích nghi trên B2 mới (topo khác), cùng khuôn tab:cltest của khối B gốc.

Đọc results/ (B gốc) và results_B2moi/ (B2 mới): report.json (test 10 đoạn, val A), events.json.
Ô = trung bình ± độ lệch chuẩn qua seed 42–46 (mỗi seed = trung bình 10 đoạn test). Ghi results_B2moi/CL_B2MOI.md/.json.

    python tools/b2/cl_b2moi_table.py
    python tools/b2/cl_b2moi_table.py --khoi B3   # thêm B3 → results_B3/CL_B3.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DIRS = {"B gốc": ROOT / "results", "B2 mới": ROOT / "results_B2moi"}
TGT = ["B2 mới"]   # khối của mục 2–3 và nơi ghi kết quả
SEEDS = (42, 43, 44, 45, 46)
M = [("macro_f1", "macro-F1 ↑"), ("binary_pr_auc", "PR-AUC ↑"), ("episode_f1", "F1 đợt ↑"), ("event_f1", "F1 sự kiện ↑"),
     ("ep_f1_link_degradation", "F1 đợt LD ↑"), ("c_index", "C-index ↑"), ("ibs", "IBS ↓"), ("mae_median", "MAE ↓")]
LOWER = {"ibs", "mae_median"}
CERES = [("Không thích nghi (zero-shot)", "reg_r1_wd"), ("Fine-tuning (20 %)", "cl_finetune_r1"),
         ("EWC λ=10", "cl_ewc_10_r1"), ("EWC λ=1e4", "cl_ewc_10000_r1"), ("Replay", "cl_replay_r1"),
         ("Fine-tuning 5 %", "cl_frac05_r1"), ("Fine-tuning 1 %", "cl_frac01_r1"),
         ("Học từ đầu chỉ trên B (scratch_B)", "cl_scratchB_r1")]
BASE = [(lab, b) for b, lab in (("gwnet", "Graph WaveNet"), ("lakha", "Lakha et al."), ("hifinet", "HiFiNet"))]


def names(base: str) -> list[tuple[int, str]]:
    return [(s, base if s == 42 else f"{base}_s{s}") for s in SEEDS]


def run(d: Path, n: str) -> dict | None:
    f = d / n / "report.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    tb = [dict(x) for x in r["test_blocks"]]
    ev = d / n / "events.json"
    if ev.exists():
        for x, e in zip(tb, json.loads(ev.read_text())["test_blocks"]):
            x["event_f1"] = e["f1"]
    out = {k: float(np.nanmean([x[k] for x in tb if x.get(k) is not None])) for k, _ in M
           if any(x.get(k) is not None for x in tb)}
    out["valA_macro_f1"] = r.get("val", {}).get("macro_f1")
    return out


def seeds(d: Path, base: str) -> dict[int, dict]:
    return {s: m for s, n in names(base) if (m := run(d, n))}


def cell(v: list[float]) -> str:
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return "—"
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "") + ("" if len(v) == 5 else f" (n={len(v)})")


def diff(a: dict, b: dict, k: str) -> str:
    c = sorted(set(a) & set(b))
    d = np.array([a[s][k] - b[s][k] for s in c if k in a[s] and k in b[s]])
    if len(d) < 2:
        return "—"
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    w = int(((d < 0) if k in LOWER else (d > 0)).sum())
    return f"{d.mean():+.3f} [{d.mean() - h:+.3f}; {d.mean() + h:+.3f}] ({w}/{len(d)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--khoi", choices=["B2", "B3"], default="B2", help="B3: thêm cột B3, ghi vào results_B3/")
    if ap.parse_args().khoi == "B3":
        DIRS["B3"] = ROOT / "results_B3"
        TGT[0] = "B3"
    T = TGT[0]
    md, js = [f"# Thích nghi trên {T} (topo khác) — so với {', '.join(k for k in DIRS if k != T)}\n",
              "Xuất phát từ checkpoint huấn luyện trên A; học trên 85 % đầu phần adapt (20 % đầu khối), chọn epoch theo "
              "15 % cuối phần adapt; test = 80 % cuối khối (chung với zero-shot). Ô = trung bình ± độ lệch chuẩn qua 5 "
              "seed. Cột cuối = macro-F1 trên val A (đo mức quên).\n"], {}
    hdr = "| Dòng | " + " | ".join(l for _, l in M) + " | val A macro-F1 |\n|---|" + "---|" * (len(M) + 1)
    for blk, d in DIRS.items():
        md.append(f"\n## 1. CERES — {blk}\n\n{hdr}")
        for lab, b in CERES:
            sm = seeds(d, b)
            if not sm:
                continue
            md.append(f"| {lab} | " + " | ".join(cell([sm[s].get(k) for s in sm]) for k, _ in M)
                      + f" | {cell([sm[s]['valA_macro_f1'] for s in sm])} |")
            js.setdefault(blk, {})[b] = sm
    d = DIRS[T]
    md.append(f"\n## 2. Baseline mạnh trên {T}: zero-shot và fine-tuning\n\n{hdr}")
    for lab, b in BASE:
        for tag, n in (("zero-shot", f"base_{b}_r1"), ("fine-tuning 20 %", f"cl_finetune_{b}_r1"),
                       ("fine-tuning 5 %", f"cl_frac05_{b}_r1")):
            sm = seeds(d, n)
            if sm:
                md.append(f"| {lab} — {tag} | " + " | ".join(cell([sm[s].get(k) for s in sm]) for k, _ in M)
                          + f" | {cell([sm[s]['valA_macro_f1'] for s in sm])} |")
                js.setdefault(T, {})[n] = sm
    md.append(f"\n## 3. Hiệu ghép cặp trên {T} (cùng seed): trung bình [KTC 95 % t] (số seed vế trái tốt hơn)\n")
    md.append("| So sánh | " + " | ".join(l for _, l in M) + " |\n|---|" + "---|" * len(M))
    zs = seeds(d, "reg_r1_wd")
    pairs = [(f"CERES {lab} − CERES zero-shot", seeds(d, b), zs) for lab, b in CERES[1:]]
    for lab, b in BASE:
        pairs.append((f"CERES fine-tuning 20 % − {lab} fine-tuning 20 %", seeds(d, "cl_finetune_r1"),
                      seeds(d, f"cl_finetune_{b}_r1")))
        pairs.append((f"CERES fine-tuning 5 % − {lab} fine-tuning 5 %", seeds(d, "cl_frac05_r1"),
                      seeds(d, f"cl_frac05_{b}_r1")))
    for lab, a, b in pairs:
        if a and b:
            md.append(f"| {lab} | " + " | ".join(diff(a, b, k) for k, _ in M) + " |")
    stem = "CL_B2MOI" if T == "B2 mới" else "CL_B3"
    (d / f"{stem}.md").write_text("\n".join(md) + "\n")
    (d / f"{stem}.json").write_text(json.dumps(js, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
