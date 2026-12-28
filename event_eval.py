"""Chấm mức SỰ KIỆN (thời gian – tập nút – nguyên nhân) từ dự đoán đã lưu: decode/events.py.

Với mỗi lượt: lấy bộ giải mã đợt đã chọn trên validation (report.json), chọn δ (gom đợt thành sự kiện) trên
validation theo F1 sự kiện, rồi chấm trên 10 đoạn test như mọi chỉ số khác (trung bình ± độ lệch chuẩn qua đoạn).
Biến thể báo kèm: chỉ thời gian (IoU_t ≥ 0,5, chung ≥ 1 nút), không xét nguyên nhân (đo phần mất do sai nguyên nhân),
ngưỡng lỏng (0,3 / 0,3). "Trần" = chính đợt thật mức nút đem gom lại (giới hạn của phép gom theo thời điểm bắt đầu).

    python event_eval.py                                    # các mô hình của bảng chính → results/EVENTS.md
    python event_eval.py --names reg_r1_wd_s43 ...          # chỉ ghi results/<lượt>/events.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from configs import config as C
from decode.episodes import clip_gt, decode
from decode.events import DELTAS, group_events, gt_events, match_events
from report import Truth, load_pred, part_steps, runs_of_steps, test_blocks

R = C.RESULTS_DIR
VARIANTS = dict(main=dict(t_thr=0.5, n_thr=0.5), time=dict(t_thr=0.5, n_thr=0.0),
                agnostic=dict(t_thr=0.5, n_thr=0.5, by_cause=False), loose=dict(t_thr=0.3, n_thr=0.3))
MODELS = [("CERES", "reg_r1_wd"), ("Graph WaveNet", "base_gwnet_r1"), ("MTGNN", "base_mtgnn_r1"),
          ("STGCN", "base_stgcn_r1"), ("TimesNet", "base_timesnet_r1"), ("iTransformer", "base_itransformer_r1"),
          ("MS-TCN", "base_mstcn_r1"), ("PA-DCL", "base_padcl_r1"), ("HistGradientBoosting", "base_hgb"),
          ("ActionFormer (ngoại tuyến)", "base_actionformer")]


def node_episodes(steps: np.ndarray, pred: dict, dec: dict) -> pd.DataFrame:
    spans = runs_of_steps(steps)
    if "prob" in pred:
        prob = pred["prob"][np.searchsorted(pred["t"], steps)]
        eps = [decode(prob[np.searchsorted(steps, s):np.searchsorted(steps, e)].astype(np.float32).argmax(-1),
                      t_offset=s, gap=dec["gap"], min_len=dec["min_len"]) for s, e in spans]
        return pd.concat(eps, ignore_index=True)
    seg = pred["segments"]
    seg = seg[(seg.score >= dec["score_thr"]) & seg.t0.between(steps[0], steps[-1])]
    return clip_gt(seg, spans)


def scores(P_ep: pd.DataFrame, G: pd.DataFrame, delta: int) -> dict:
    P = group_events(P_ep, delta)
    out = {}
    for v, kw in VARIANTS.items():
        m = match_events(P, G, **kw)
        pre = "" if v == "main" else f"{v}_"
        out[f"{pre}f1"] = m["macro_f1"] if v != "agnostic" else m["micro_f1"]
        if v == "main":
            out.update(p=m["macro_p"], r=m["macro_r"], micro_f1=m["micro_f1"], mean_tiou=m["mean_tiou"],
                       mean_node_iou=m["mean_node_iou"], start_err=m["start_err"], end_err=m["end_err"],
                       frag_rate=m["frag_rate"], merge_rate=m["merge_rate"], n_pred=len(P), n_gt=len(G),
                       **{f"f1_{c}": d["f1"] for c, d in m["per_cause"].items()})
    return out


def evaluate(name: str, trA: Truth, trB: Truth) -> dict | None:
    rep_f = R / name / "report.json"
    pv, pt = load_pred(name, "val"), load_pred(name, "test")
    if not rep_f.exists() or pv is None or pt is None or not ("prob" in pv or "segments" in pv):
        return None
    dec = json.loads(rep_f.read_text())["decoder"]
    va = part_steps(trA, "val")
    Pv, Gv = node_episodes(va, pv, dec), gt_events(clip_gt(trA.episodes, runs_of_steps(va)))
    val = {d: match_events(group_events(Pv, d), Gv)["macro_f1"] for d in DELTAS}
    delta = max(DELTAS, key=lambda d: (val[d], -d))
    rows = []
    for b in test_blocks(part_steps(trB, "test")):
        rows.append(scores(node_episodes(b, pt, dec), gt_events(clip_gt(trB.episodes, runs_of_steps(b))), delta))
    out = dict(name=name, delta=delta, val_f1_by_delta=val, test_blocks=rows, test=summarize(rows))
    (R / name / "events.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def ceiling(trB: Truth, delta: int) -> list[dict]:
    """Đợt thật mức nút gom lại bằng chính quy tắc gom: trần của phép đo."""
    rows = []
    for b in test_blocks(part_steps(trB, "test")):
        ep = clip_gt(trB.episodes, runs_of_steps(b))
        rows.append(scores(ep[["node_id", "cause", "t0", "t1"]], gt_events(ep), delta))
    return rows


def summarize(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        if len(v):
            out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    return out


def fmt(s: dict, k: str, d: int = 3) -> str:
    return f"{s[k]['mean']:.{d}f} ± {s[k]['std']:.{d}f}" if k in s else "—"


def table(res: list[tuple[str, dict]]) -> str:
    cols = [("f1", "F1 sự kiện ↑"), ("p", "P ↑"), ("r", "R ↑"), ("time_f1", "F1 chỉ thời gian ↑"),
            ("agnostic_f1", "F1 bỏ qua nguyên nhân ↑"), ("loose_f1", "F1 ngưỡng 0,3 ↑"), ("mean_node_iou", "IoU tập nút ↑"),
            ("mean_tiou", "IoU thời gian ↑"), ("start_err", "lệch đầu (bước)"), ("frag_rate", "tỉ lệ tách ↓"),
            ("merge_rate", "tỉ lệ gộp ↓")]
    md = "| Mô hình | δ | " + " | ".join(c[1] for c in cols) + " |\n|---|---|" + "---|" * len(cols) + "\n"
    for lab, r in res:
        md += f"| {lab} | {r.get('delta', '—')} | " + " | ".join(fmt(r["test"], k, 2 if k == "start_err" else 3)
                                                          for k, _ in cols) + " |\n"
    return md


def paired(ref: dict, res: list[tuple[str, dict]]) -> str:
    cols = [("f1", "F1 sự kiện"), ("time_f1", "F1 chỉ thời gian"), ("agnostic_f1", "F1 bỏ qua nguyên nhân"),
            ("mean_node_iou", "IoU tập nút")]
    md = "| CERES − … | " + " | ".join(c[1] for c in cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    for lab, r in res:
        cells = []
        for k, _ in cols:
            d = np.array([a[k] - b[k] for a, b in zip(ref["test_blocks"], r["test_blocks"])
                          if a.get(k) is not None and b.get(k) is not None])
            cells.append(f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} ({(d > 0).sum()}/{len(d)})" if len(d) > 1 else "—")
        md += f"| {lab} | " + " | ".join(cells) + " |\n"
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*")
    args = ap.parse_args()
    trA, trB = Truth("A"), Truth("B")
    if args.names:
        for n in args.names:
            r = evaluate(n, trA, trB)
            print(n, "—" if r is None else f"δ={r['delta']} F1 sự kiện {r['test']['f1']['mean']:.4f}", flush=True)
        return
    res = []
    for lab, n in MODELS:
        r = evaluate(n, trA, trB)
        if r is not None:
            res.append((lab, r))
            print(lab, f"δ={r['delta']} F1 sự kiện {r['test']['f1']['mean']:.4f}", flush=True)
    d0 = res[0][1]["delta"]
    ceil = dict(delta=d0, test=summarize(ceiling(trB, d0)))
    per = "| Mô hình | " + " | ".join(C.CAUSES) + " |\n|---|" + "---|" * len(C.CAUSES) + "\n"
    for lab, r in res:
        per += f"| {lab} | " + " | ".join(fmt(r["test"], f"f1_{c}") for c in C.CAUSES) + " |\n"
    md = ["# Đánh giá mức sự kiện (thời gian – tập nút – nguyên nhân), test khối B, 10 đoạn\n",
          "Sự kiện thật = các đợt mức nút cùng `event_id` (nguyên nhân, [đầu sớm nhất, cuối muộn nhất], tập nút). Sự kiện "
          "dự đoán = đợt mức nút (bộ giải mã chọn trên val) gom theo cùng nguyên nhân, đầu cách đầu nhóm ≤ δ bước, "
          "δ chọn trên val. Khớp một–một khi cùng nguyên nhân, IoU thời gian ≥ 0,5 và IoU tập nút (Jaccard) ≥ 0,5. "
          "F1 = trung bình 5 nguyên nhân; 'bỏ qua nguyên nhân' = F1 micro khi ghép không xét nguyên nhân; 'chỉ thời gian' "
          "= IoU thời gian ≥ 0,5 và chung ≥ 1 nút. Tách = tỉ lệ sự kiện thật bị ≥ 2 sự kiện dự đoán chạm vào; gộp = tỉ lệ "
          "sự kiện dự đoán chạm ≥ 2 sự kiện thật (cùng nguyên nhân, chồng thời gian, chung nút).\n\n",
          table(res), "\n**Trần của phép gom** (đợt thật mức nút đem gom lại, δ = "
          f"{d0}): F1 sự kiện {fmt(ceil['test'], 'f1')}, tỉ lệ gộp {fmt(ceil['test'], 'merge_rate')}.\n",
          "\n## F1 sự kiện theo nguyên nhân\n\n", per,
          "\n## Hiệu theo cặp CERES − mô hình khác trên cùng đoạn (trung bình ± độ lệch chuẩn, số đoạn CERES hơn)\n\n",
          paired(res[0][1], res[1:])]
    (R / "EVENTS.md").write_text("".join(md))
    print("→ results/EVENTS.md")


if __name__ == "__main__":
    main()
