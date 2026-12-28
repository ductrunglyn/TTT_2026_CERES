"""Nhận xét 7 qua nhiều seed: điểm vận hành chọn trên validation, áp lên test, cho từng seed huấn luyện.

Cùng quy trình với operating_eval.py (quét θ trên val khối A; recall mục tiêu 0,80 và ngân sách 0,40 cảnh báo giả /
nút–ngày; bộ giải mã đợt của từng lượt). Mỗi lượt ghi results/<lượt>/operating.json (bỏ qua nếu đã có). Bảng:
trung bình qua seed của (trung bình 10 đoạn) ± độ lệch chuẩn qua seed; hiệu CERES − đối chứng trên cùng seed
(số seed CERES tốt hơn; số cặp seed × đoạn CERES tốt hơn) → results/OPERATING_SEEDS.md.

    python tools/operating_seeds.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from decode.episodes import clip_gt
from operating_eval import BUDGET, RECALL_TARGET, THETAS, detect_metrics, infer, labels, stream
from report import Truth, part_steps, runs_of_steps, test_blocks

R = C.RESULTS_DIR
SEEDS = (42, 43, 44, 45, 46)
MODELS = [("CERES (1,15 M)", "reg_r1_wd"), ("Graph WaveNet cỡ gốc (0,90 M)", "base_gwnet_r1"),
          ("Graph WaveNet mở rộng (1,16 M)", "tn2_gwnet_l"), ("PA-DCL (0,46 M)", "base_padcl_r1")]
PAIRS = [("CERES − Graph WaveNet cỡ gốc", "reg_r1_wd", "base_gwnet_r1"),
         ("CERES − Graph WaveNet mở rộng", "reg_r1_wd", "tn2_gwnet_l"),
         ("CERES − PA-DCL", "reg_r1_wd", "base_padcl_r1")]
# (điểm vận hành, khoá, tên cột, nhỏ hơn là tốt)
COLS = [("default", "recall", "mặc định: recall", False), ("default", "fa", "mặc định: cảnh báo giả", True),
        ("recall_target", "recall", "recall 0,80: recall", False),
        ("recall_target", "fa", "recall 0,80: cảnh báo giả", True),
        ("budget", "recall", "ngân sách 0,40: recall", False), ("budget", "fa", "ngân sách 0,40: cảnh báo giả", True),
        ("default", "recall_link_degradation", "mặc định: recall LD", False)]


def run_name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_s{seed}"


def evaluate(name: str, ctx: dict) -> dict:
    f = R / name / "operating.json"
    if f.exists():
        return json.loads(f.read_text())
    dec = json.loads((R / name / "report.json").read_text())["decoder"]
    iv = infer(name, "A", "val", hazard=False)
    curve = {th: detect_metrics(stream(ctx["va"], iv, labels(iv["prob"], th), dec), ctx["gt_val"], len(ctx["va"]))[0]
             for th in THETAS}
    del iv
    ok_r = [th for th in THETAS if curve[th]["recall"] >= RECALL_TARGET]
    th_r = min(ok_r, key=lambda th: curve[th]["fa"]) if ok_r else max(THETAS, key=lambda th: curve[th]["recall"])
    ok_b = [th for th in THETAS if curve[th]["fa"] <= BUDGET]
    th_b = max(ok_b, key=lambda th: curve[th]["recall"]) if ok_b else min(THETAS, key=lambda th: curve[th]["fa"])
    it = infer(name, "B", "test", hazard=False)
    out = dict(theta=dict(recall_target=th_r, budget=th_b), blocks={})
    for pt, th in dict(default=None, recall_target=th_r, budget=th_b).items():
        lab_all = labels(it["prob"], th)
        out["blocks"][pt] = [detect_metrics(stream(b, it, lab_all, dec), gt, len(b))[0]
                             for b, gt in zip(ctx["blocks"], ctx["gts"])]
    f.write_text(json.dumps(out, default=float))
    print(name, "θ", th_r, th_b, flush=True)
    return out


def main() -> None:
    trA, trB = Truth("A"), Truth("B")
    va = part_steps(trA, "val")
    blocks = test_blocks(part_steps(trB, "test"))
    ctx = dict(va=va, gt_val=clip_gt(trA.episodes, runs_of_steps(va)).reset_index(drop=True), blocks=blocks,
               gts=[clip_gt(trB.episodes, runs_of_steps(b)).reset_index(drop=True) for b in blocks])
    res = {}
    for _, base in MODELS:
        for s in SEEDS:
            n = run_name(base, s)
            if (R / n / "report.json").exists() and (R / n / "best.json").exists():
                res[(base, s)] = evaluate(n, ctx)

    def seg(base, s, pt, k):
        return np.array([r.get(k, np.nan) for r in res[(base, s)]["blocks"][pt]], float)

    L = ["# Nhận xét 7 qua nhiều seed — điểm vận hành chọn trên validation, test khối B\n",
         "θ chọn trên val khối A riêng cho từng lượt (recall mục tiêu 0,80: ít cảnh báo giả nhất trong các θ đạt recall "
         "val ≥ 0,80; ngân sách: recall val cao nhất trong các θ có ≤ 0,40 cảnh báo giả / nút–ngày). Mỗi ô: trung bình qua "
         "seed của (trung bình 10 đoạn) ± độ lệch chuẩn qua seed. Cảnh báo giả tính trên nút–ngày.\n",
         "## Giá trị\n", "| Mô hình | số seed | θ (recall 0,80 / ngân sách) | " + " | ".join(c[2] for c in COLS) + " |",
         "|---|---|---|" + "---|" * len(COLS)]
    for lab, base in MODELS:
        ss = [s for s in SEEDS if (base, s) in res]
        if not ss:
            continue
        ths = ", ".join(f"{res[(base, s)]['theta']['recall_target']:.2f}/{res[(base, s)]['theta']['budget']:.2f}"
                        for s in ss)
        cells = []
        for pt, k, _, _ in COLS:
            v = np.array([np.nanmean(seg(base, s, pt, k)) for s in ss])
            cells.append(f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else ""))
        L.append(f"| {lab} | {len(ss)} | {ths} | " + " | ".join(cells) + " |")
    L += ["\n## Hiệu ghép cặp trên cùng seed (số seed tốt hơn; số cặp seed × đoạn tốt hơn)\n",
          "| Cặp | số seed | " + " | ".join(c[2] for c in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for lab, a, b in PAIRS:
        ss = [s for s in SEEDS if (a, s) in res and (b, s) in res]
        if not ss:
            continue
        cells = []
        for pt, k, _, lower in COLS:
            segs = [seg(a, s, pt, k) - seg(b, s, pt, k) for s in ss]
            d = np.array([np.nanmean(x) for x in segs])
            allv = np.concatenate(segs)
            allv = allv[np.isfinite(allv)]
            w = int(((d < 0) if lower else (d > 0)).sum())
            ws = int(((allv < 0) if lower else (allv > 0)).sum())
            cells.append(f"{d.mean():+.3f}" + (f" ± {d.std(ddof=1):.3f}" if len(d) > 1 else "")
                         + f" ({w}/{len(d)}; {ws}/{len(allv)})")
        L.append(f"| {lab} | {len(ss)} | " + " | ".join(cells) + " |")
    L += ["\n## Theo từng seed: cảnh báo giả ở recall 0,80 (recall đạt được trên test)\n",
          "| Mô hình | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|" + "---|" * len(SEEDS)]
    for lab, base in MODELS:
        L.append(f"| {lab} | " + " | ".join(
            f"{np.nanmean(seg(base, s, 'recall_target', 'fa')):.3f} ({np.nanmean(seg(base, s, 'recall_target', 'recall')):.3f})"
            if (base, s) in res else "—" for s in SEEDS) + " |")
    (R / "OPERATING_SEEDS.md").write_text("\n".join(L) + "\n")
    print("→ results/OPERATING_SEEDS.md")


if __name__ == "__main__":
    main()
