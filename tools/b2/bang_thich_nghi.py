"""Hai bảng so sánh 13 mô hình trên B gốc và B2 mới — cùng tập test (80 % cuối khối, 10 đoạn):

  Bảng 1 — CHƯA thích nghi: mọi mô hình chỉ huấn luyện trên A.
  Bảng 2 — THÍCH NGHI: mọi mô hình fine-tune trên 20 % đầu khối (và 5 %), cùng train_cl.py / CL_TRAIN.
  Bảng 3 — đóng góp của bước thích nghi: (đã thích nghi) − (chưa thích nghi) của từng mô hình, ghép cặp cùng seed.

Ô = trung bình ± độ lệch chuẩn qua seed 42–46 (mỗi seed = trung bình 10 đoạn test). Hiệu ghép cặp = trung bình
[KTC 95 % t qua seed] (số seed vế trái tốt hơn). Ghi results_B2moi/BANG_THICH_NGHI.md và .json.

    python tools/b2/bang_thich_nghi.py
    python tools/b2/bang_thich_nghi.py --khoi B3   # thêm B3 → results_B3/BANG_THICH_NGHI.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DIRS = {"B gốc": ROOT / "results", "B2 mới": ROOT / "results_B2moi"}
TGT = ["B2 mới"]   # khối ghi kết quả
SEEDS = (42, 43, 44, 45, 46)
M = [("macro_f1", "macro-F1 ↑"), ("binary_pr_auc", "PR-AUC ↑"), ("episode_f1", "F1 đợt ↑"),
     ("event_f1", "F1 sự kiện ↑"), ("c_index", "C-index ↑"), ("ibs", "IBS ↓"), ("mae_median", "MAE ↓")]
LOWER = {"ibs", "mae_median"}
NO_SURV = {"mstcn"}
SURV = {"c_index", "ibs", "mae_median"}
# (nhãn, khoá, lượt chưa thích nghi, lượt fine-tune 20 %, lượt fine-tune 5 %)
MODELS = [("CERES", "ceres", "reg_r1_wd", "cl_finetune_r1", "cl_frac05_r1")] + [
    (lab, k, z, f"cl_finetune_{k}_r1", f"cl_frac05_{k}_r1") for lab, k, z in (
        ("Graph WaveNet cỡ gốc", "gwnet", "base_gwnet_r1"), ("Graph WaveNet mở rộng (cùng cỡ)", "gwnetl", "tn2_gwnet_l"),
        ("MTGNN", "mtgnn", "base_mtgnn_r1"), ("STGCN", "stgcn", "base_stgcn_r1"),
        ("TimesNet", "timesnet", "base_timesnet_r1"), ("iTransformer", "itransformer", "base_itransformer_r1"),
        ("MS-TCN", "mstcn", "base_mstcn_r1"), ("PA-DCL", "padcl", "base_padcl_r1"), ("DCRNN", "dcrnn", "base_dcrnn_r1"),
        ("Lakha et al.", "lakha", "base_lakha_r1"), ("HiFiNet", "hifinet", "base_hifinet_r1"))]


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
    out["valA"] = r.get("val", {}).get("macro_f1")
    return out


def seeds(d: Path, base: str) -> dict[int, dict]:
    return {s: m for s in SEEDS if (m := run(d, base if s == 42 else f"{base}_s{s}"))}


def ok(key: str, k: str) -> bool:
    return not (key in NO_SURV and k in SURV)


def cell(sm: dict, k: str) -> str:
    v = np.array([sm[s][k] for s in sm if sm[s].get(k) is not None], float)
    if not len(v):
        return "—"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" + ("" if len(v) == 5 else f" (n={len(v)})") if len(v) > 1 \
        else f"{v.mean():.3f} (n=1)"


def mean(sm: dict, k: str) -> float | None:
    v = [sm[s][k] for s in sm if sm[s].get(k) is not None]
    return float(np.mean(v)) if v else None


def diff(a: dict, b: dict, k: str) -> str:
    c = sorted(set(a) & set(b))
    d = np.array([a[s][k] - b[s][k] for s in c if a[s].get(k) is not None and b[s].get(k) is not None])
    if len(d) < 2:
        return "—"
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    w = int(((d < 0) if k in LOWER else (d > 0)).sum())
    star = "*" if (d.mean() - h > 0 or d.mean() + h < 0) else ""
    return f"{d.mean():+.3f}{star} [{d.mean() - h:+.3f}; {d.mean() + h:+.3f}] ({w}/{len(d)})"


def table(md: list, js: dict, title: str, col: int, blk: str) -> None:
    d = DIRS[blk]
    S = {m[0]: seeds(d, m[col]) for m in MODELS}
    md.append(f"\n### {title} — {blk}\n")
    md.append("| Mô hình | seed | " + " | ".join(l for _, l in M) + " | val A macro-F1 |\n|---|---|" + "---|" * (len(M) + 1))
    for lab, key, *_ in MODELS:
        sm = S[lab]
        if not sm:
            md.append(f"| {lab} | 0 | " + " | ".join("chưa có" for _ in M) + " | — |")
            continue
        md.append(f"| {lab} | {len(sm)} | " + " | ".join(cell(sm, k) if ok(key, k) else "—" for k, _ in M)
                  + f" | {cell(sm, 'valA')} |")
        js.setdefault(title, {}).setdefault(blk, {})[lab] = {k: [sm[s].get(k) for s in sorted(sm)] for k, _ in M}
    # thứ hạng CERES
    ranks = []
    for k, l in M:
        v = {lab: mean(S[lab], k) for lab, key, *_ in MODELS if S[lab] and ok(key, k) and mean(S[lab], k) is not None}
        if "CERES" not in v:
            continue
        order = sorted(v, key=lambda n: v[n] if k in LOWER else -v[n])
        ranks.append(f"{l} {order.index('CERES') + 1}/{len(v)} (đầu: {order[0]})")
    md.append("\nHạng CERES: " + "; ".join(ranks) + ".\n")
    md.append(f"\nHiệu ghép cặp CERES − đối chứng ({blk}; * = KTC 95 % không chứa 0)\n")
    md.append("| Đối chứng | " + " | ".join(l for _, l in M) + " |\n|---|" + "---|" * len(M))
    for lab, key, *_ in MODELS[1:]:
        if S[lab] and S["CERES"]:
            md.append(f"| {lab} | " + " | ".join(diff(S["CERES"], S[lab], k) if ok(key, k) else "—" for k, _ in M) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--khoi", choices=["B2", "B3"], default="B2", help="B3: thêm cột B3, ghi vào results_B3/")
    if ap.parse_args().khoi == "B3":
        DIRS["B3"] = ROOT / "results_B3"
        TGT[0] = "B3"
    md = [f"# Bảng 1–3: CERES và 11 baseline, chưa thích nghi và thích nghi — {', '.join(DIRS)}\n",
          "Mọi số trên CÙNG tập test: 80 % cuối khối (sau 20 % adapt + 168 bước đệm), 10 đoạn. Chưa thích nghi = "
          "checkpoint huấn luyện trên A. Thích nghi = fine-tune từ checkpoint đó trên 85 % đầu phần adapt, chọn epoch "
          "theo 15 % cuối phần adapt (train_cl.py, CL_TRAIN giống nhau cho mọi mô hình). B2 mới, B3: đồ thị cố định theo "
          "khối (CERES_TEST_GRAPH=B). Cột val A macro-F1 = mức quên trên khối A.\n"]
    js: dict = {}
    for title, col in (("Bảng 1. Chưa thích nghi", 2), ("Bảng 2a. Thích nghi — fine-tune 20 %", 3),
                       ("Bảng 2b. Thích nghi — fine-tune 5 %", 4)):
        md.append(f"\n## {title}\n")
        for blk in DIRS:
            table(md, js, title, col, blk)
    md.append("\n## Bảng 3. Đóng góp của bước thích nghi: (fine-tune 20 %) − (chưa thích nghi), cùng mô hình, cùng seed\n")
    for blk, d in DIRS.items():
        md.append(f"\n### {blk}\n")
        md.append("| Mô hình | " + " | ".join(l for _, l in M) + " | val A macro-F1 |\n|---|" + "---|" * (len(M) + 1))
        for lab, key, z, ft, _ in MODELS:
            a, b = seeds(d, ft), seeds(d, z)
            if a and b:
                md.append(f"| {lab} | " + " | ".join(diff(a, b, k) if ok(key, k) else "—" for k, _ in M)
                          + f" | {diff(a, b, 'valA')} |")
    out = DIRS[TGT[0]] / "BANG_THICH_NGHI"
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    out.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
