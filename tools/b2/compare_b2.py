"""So sánh khối B gốc với B2 (topo khác) — cùng checkpoint, cùng bộ giải mã chỉnh trên val A.

Đọc results/<lượt>/{report,events}.json (B) và <thư mục B2>/<lượt>/{report,events}.json (B2).
Mỗi lượt = trung bình 10 đoạn test; ô bảng = trung bình ± độ lệch chuẩn qua seed 42–46.
Ghi <thư mục B2>/B2_COMPARE.md và .json.

    python tools/b2/compare_b2.py                               # B2 (topo khác), giao thức chính
    python tools/b2/compare_b2.py --b2 results_B3 --nhan B3     # khối B3 → results_B3/B3_COMPARE.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DIRS = {"B": ROOT / "results", "B2": ROOT / "results_B2moi"}
SEEDS = (42, 43, 44, 45, 46)
METRICS = [("macro_f1", "macro-F1 ↑"), ("binary_pr_auc", "PR-AUC ↑"), ("episode_f1", "F1 đợt ↑"),
           ("event_f1", "F1 sự kiện ↑"), ("ep_f1_link_degradation", "F1 đợt LD ↑"),
           ("ep_r_link_degradation", "recall đợt LD ↑"), ("c_index", "C-index ↑"), ("ibs", "IBS ↓"),
           ("mae_median", "MAE ↓")]
LOWER = {"ibs", "mae_median"}
MODELS = [("CERES (r1_wd)", "reg_r1_wd"), ("Graph WaveNet cỡ gốc", "base_gwnet_r1"),
          ("Graph WaveNet mở rộng (cùng cỡ)", "tn2_gwnet_l"),
          ("MTGNN", "base_mtgnn_r1"), ("STGCN", "base_stgcn_r1"),
          ("TimesNet", "base_timesnet_r1"), ("iTransformer", "base_itransformer_r1"), ("MS-TCN", "base_mstcn_r1"),
          ("PA-DCL", "base_padcl_r1"), ("DCRNN", "base_dcrnn_r1"), ("Lakha et al.", "base_lakha_r1"),
          ("HiFiNet", "base_hifinet_r1")]
GRID = [("r0_base", "reg_r0_base"), ("r1_wd (CERES chính)", "reg_r1_wd"), ("r2_drop", "reg_r2_drop"),
        ("r3_noise", "reg_r3_noise"), ("r4_small", "reg_r4_small"),
        ("r5_all", "reg_r5_all")]
NO_SURV = {"base_mstcn_r1"}
SURV = {"c_index", "ibs", "mae_median"}


def blocks(d: Path, n: str) -> list[dict] | None:
    f = d / n / "report.json"
    if not f.exists():
        return None
    rows = [dict(r) for r in json.loads(f.read_text()).get("test_blocks", [])]
    ev = d / n / "events.json"
    if rows and ev.exists():
        for r, e in zip(rows, json.loads(ev.read_text())["test_blocks"]):
            r["event_f1"] = e["f1"]
    return rows or None


def run_mean(d: Path, n: str) -> dict | None:
    b = blocks(d, n)
    if not b:
        return None
    return {k: float(np.nanmean([r[k] for r in b if r.get(k) is not None])) for k, _ in METRICS
            if any(r.get(k) is not None for r in b)}


def seed_means(blk: str, base: str) -> dict[int, dict]:
    out = {}
    for s in SEEDS:
        m = run_mean(DIRS[blk], base if s == 42 else f"{base}_s{s}")
        if m:
            out[s] = m
    return out


def ok(base: str, k: str) -> bool:
    return not (base in NO_SURV and k in SURV)


def fmt(v: np.ndarray) -> str:
    if not len(v):
        return "—"
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2", default="results_B2moi")
    ap.add_argument("--nhan", default="B2", help="tên khối trong tiêu đề và tên tệp (B2 | B3)")
    args = ap.parse_args()
    DIRS["B2"] = ROOT / args.b2
    js: dict = {"models": {}, "pairs": {}, "grid": {}, "rank": {}}
    md = ["# B2 — lịch sự cố độc lập: so với khối B gốc\n",
          "Cùng checkpoint huấn luyện trên A (không huấn luyện lại, không chọn lại cấu hình); bộ giải mã đợt chỉnh trên "
          "val A; test = 80 % cuối khối, 10 đoạn. Ô = trung bình ± độ lệch chuẩn qua seed 42–46 "
          "(mỗi seed = trung bình 10 đoạn).\n"]

    # ---- 1. bảng mô hình: B | B2
    for blk in ("B", "B2"):
        md.append(f"\n## 1{'a' if blk == 'B' else 'b'}. Khối {blk}\n")
        md.append("| Mô hình | seed | " + " | ".join(m[1] for m in METRICS) + " |\n|---|---|" + "---|" * len(METRICS))
        for lab, base in MODELS:
            sm = seed_means(blk, base)
            cells = [fmt(np.array([sm[s][k] for s in sm if k in sm[s]])) if ok(base, k) else "—" for k, _ in METRICS]
            md.append(f"| {lab} | {len(sm)} | " + " | ".join(cells) + " |")
            js["models"].setdefault(base, {})[blk] = {
                k: [sm[s].get(k) for s in sorted(sm)] for k, _ in METRICS if ok(base, k)}

    # ---- 2. thứ hạng theo từng chỉ số: B vs B2
    md.append("\n## 2. Thứ hạng 12 mô hình — B so với B2\n")
    md.append("| Chỉ số | hạng CERES ở B | hạng CERES ở B2 | mô hình đứng đầu B | đứng đầu B2 | Spearman ρ (B, B2) |\n"
              "|---|---|---|---|---|---|")
    for k, lab in METRICS:
        sc = {}
        for blk in ("B", "B2"):
            vals = {}
            for name, base in MODELS:
                sm = seed_means(blk, base)
                v = [sm[s][k] for s in sm if k in sm[s]]
                if v and ok(base, k):
                    vals[name] = float(np.mean(v))
            sc[blk] = vals
        common = [n for n in sc["B"] if n in sc["B2"]]
        if len(common) < 3:
            continue
        sign = 1 if k in LOWER else -1
        rank = {blk: sorted(common, key=lambda n: sign * sc[blk][n]) for blk in sc}
        rho = stats.spearmanr([sc["B"][n] for n in common], [sc["B2"][n] for n in common]).statistic
        cr = {blk: rank[blk].index("CERES (r1_wd)") + 1 for blk in rank}
        md.append(f"| {lab} | {cr['B']}/{len(common)} | {cr['B2']}/{len(common)} | {rank['B'][0]} | "
                  f"{rank['B2'][0]} | {rho:.3f} |")
        js["rank"][k] = dict(ceres_rank_B=cr["B"], ceres_rank_B2=cr["B2"], n=len(common), top_B=rank["B"][0],
                             top_B2=rank["B2"][0], spearman=float(rho))

    # ---- 3. hiệu ghép cặp CERES − đối chứng, cùng seed
    md.append("\n## 3. Hiệu ghép cặp CERES − đối chứng (cùng seed): trung bình [KTC 95 % t qua seed] (số seed CERES hơn)\n")
    md.append("| Đối chứng | khối | " + " | ".join(m[1] for m in METRICS) + " |\n|---|---|" + "---|" * len(METRICS))
    for lab, base in MODELS[1:]:
        for blk in ("B", "B2"):
            a, b = seed_means(blk, "reg_r1_wd"), seed_means(blk, base)
            common = sorted(set(a) & set(b))
            cells = []
            for k, _ in METRICS:
                d = np.array([a[s][k] - b[s][k] for s in common if k in a[s] and k in b[s]])
                if not ok(base, k) or not len(d):
                    cells.append("—")
                    continue
                wins = int(((d < 0) if k in LOWER else (d > 0)).sum())
                if len(d) > 1:
                    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    cells.append(f"{d.mean():+.3f} [{d.mean() - h:+.3f}; {d.mean() + h:+.3f}] ({wins}/{len(d)})")
                else:
                    cells.append(f"{d.mean():+.3f} ({wins}/1)")
                js["pairs"].setdefault(base, {}).setdefault(blk, {})[k] = d.tolist()
            md.append(f"| {lab} | {blk} | " + " | ".join(cells) + " |")

    # ---- 4. lưới 6 cấu hình (seed 42)
    md.append("\n## 4. Lưới 6 cấu hình CERES (seed 42) — B so với B2\n")
    md.append("| Cấu hình | khối | " + " | ".join(m[1] for m in METRICS) + " |\n|---|---|" + "---|" * len(METRICS))
    for lab, n in GRID + [("Graph WaveNet cỡ gốc (tham chiếu)", "base_gwnet_r1")]:
        for blk in ("B", "B2"):
            m = run_mean(DIRS[blk], n)
            if m is None:
                continue
            md.append(f"| {lab} | {blk} | " + " | ".join(f"{m[k]:.3f}" if k in m else "—" for k, _ in METRICS) + " |")
            js["grid"].setdefault(n, {})[blk] = m

    txt = "\n".join(md) + "\n"
    if args.nhan != "B2":
        txt = txt.replace("B2", args.nhan)
    (DIRS["B2"] / f"{args.nhan}_COMPARE.md").write_text(txt)
    (DIRS["B2"] / f"{args.nhan}_COMPARE.json").write_text(json.dumps(js, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
