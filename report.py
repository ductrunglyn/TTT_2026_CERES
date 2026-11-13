"""Chấm điểm thống nhất cho mọi mô hình từ các tệp dự đoán đã lưu.

  1. Trên VAL: chỉnh bộ giải mã đợt (khe, độ dài tối thiểu — từng nguyên nhân) / ngưỡng điểm (ActionFormer) và chấm.
  2. Trên TEST: chia test thành N_TEST_BLOCKS đoạn liền, tính từng chỉ số trên mỗi đoạn, báo trung bình ± độ lệch
     chuẩn (ddof = 1) qua các đoạn. Không chỉnh gì dựa trên test.
Kết quả: results/<tên>/report.json và results/SUMMARY.md.

    python report.py --val-only     # trước khi mở test
    python report.py                # sau khi đã có pred_test.npz của mọi mô hình
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from configs import config as C
from data.dataset import split_codes, PART
from decode.episodes import clip_gt, decode, match
from evaluation.metrics import KaplanMeierByCause, classification, survival

GAPS, MIN_LENS = (0, 1, 2, 3, 5, 8), (1, 2, 3, 4, 6, 8)
KM_NAME = "base_km"


class Truth:
    def __init__(self, block: str):
        d = C.CACHE_DIR / block
        self.y, self.t_rem, self.cens, self.age = (np.load(d / f"{k}.npy") for k in ("y", "t_rem", "censored", "age"))
        self.episodes = pd.read_parquet(d / "episodes.parquet")
        self.code = split_codes(block, len(self.y))


def part_steps(tr: Truth, part: str) -> np.ndarray:
    return np.flatnonzero(tr.code == PART[part])


def test_blocks(steps: np.ndarray) -> list[np.ndarray]:
    return np.array_split(steps, C.N_TEST_BLOCKS)


def runs_of_steps(steps: np.ndarray) -> list[tuple[int, int]]:
    br = np.flatnonzero(np.diff(steps) != 1)
    starts = np.concatenate([[0], br + 1])
    ends = np.concatenate([br + 1, [len(steps)]])
    return [(int(steps[a]), int(steps[b - 1]) + 1) for a, b in zip(starts, ends)]


# ------------------------------------------------------------------ chấm một tập bước
def score_steps(tr: Truth, steps: np.ndarray, pred: dict, dec: dict | None, km: KaplanMeierByCause) -> dict:
    res = {}
    y = tr.y[steps]
    if "prob" in pred:
        pos = np.searchsorted(pred["t"], steps)
        prob = pred["prob"][pos].astype(np.float32)
        cls = classification(y.reshape(-1), prob.reshape(-1, C.N_CLASSES))
        res.update(macro_f1=cls["macro_f1"], macro_p=cls["macro_p"], macro_r=cls["macro_r"],
                   binary_pr_auc=cls["binary_pr_auc"], **{f"{m}_{c}": v for m in ("f1", "p", "r")
                                                         for c, v in cls[m].items()})
        eps, spans = [], runs_of_steps(steps)
        for s, e in spans:
            p = prob[np.searchsorted(steps, s):np.searchsorted(steps, e)]
            eps.append(decode(p.argmax(-1), t_offset=s, gap=dec["gap"], min_len=dec["min_len"]))
        res.update(episode_scores(pd.concat(eps, ignore_index=True), clip_gt(tr.episodes, spans)))
    if "score" in pred:                                            # GDN: điểm nhị phân không giám sát
        pos = np.searchsorted(pred["t"], steps)
        sc, yy = pred["score"][pos].reshape(-1), y.reshape(-1)
        keep = yy != C.IGNORE
        res["binary_pr_auc"] = float(average_precision_score(yy[keep] > 0, sc[keep]))
    if "segments" in pred:                                         # ActionFormer: đợt có điểm
        seg = pred["segments"]
        spans = runs_of_steps(steps)
        seg = seg[(seg.score >= dec["score_thr"]) & seg.t0.between(steps[0], steps[-1])]
        res.update(episode_scores(clip_gt(seg, spans), clip_gt(tr.episodes, spans)))
    surv = None
    if "surv" in pred:
        sel = np.isin(pred["t_anom"], steps)
        ta, na, surv = pred["t_anom"][sel], pred["n_anom"][sel], pred["surv"][sel].astype(np.float32)
    elif pred.get("km"):
        ta, na = np.nonzero(y > 0)
        ta = steps[ta]
        surv = km(tr.y[ta, na] - 1, tr.age[ta, na])
    if surv is not None:
        s = survival(surv, tr.t_rem[ta, na].astype(np.int64), tr.cens[ta, na])
        res.update({k: v for k, v in s.items() if k != "n"})
    return res


def episode_scores(pred: pd.DataFrame, gt: pd.DataFrame) -> dict:
    """Đầu ra 2: P / R / F1 (trung bình theo nguyên nhân) ở IoU 0,5 (chỉ số chính) và F1 ở IoU 0,3 / 0,7;
    sai lệch đầu / cuối đợt (trung vị, bước; dương = trễ) trên các cặp khớp ở IoU 0,5."""
    m = match(pred, gt)
    per = m["per_cause"]
    res = dict(episode_f1=m["macro_f1"], episode_p=float(np.mean([v["precision"] for v in per.values()])),
               episode_r=float(np.mean([v["recall"] for v in per.values()])),
               episode_start_err=m["start_error_median"], episode_end_err=m["end_error_median"],
               **{f"ep_{k}_{c}": v[key] for c, v in per.items()
                  for k, key in (("f1", "f1"), ("p", "precision"), ("r", "recall"))})
    for thr in (0.3, 0.7):
        res[f"episode_f1_iou{int(thr * 10)}"] = match(pred, gt, iou_thr=thr)["macro_f1"]
    return res


def tune_decoder(tr: Truth, steps: np.ndarray, pred: dict) -> dict:
    """Từng nguyên nhân độc lập: (khe, độ dài tối thiểu) cho F1 đợt cao nhất trên val."""
    spans = runs_of_steps(steps)
    gt = clip_gt(tr.episodes, spans)
    prob = pred["prob"][np.searchsorted(pred["t"], steps)]
    lab = [prob[np.searchsorted(steps, s):np.searchsorted(steps, e)].argmax(-1) for s, e in spans]
    best = {c: (-1.0, 2, 3) for c in C.CAUSES}
    for g, ml in product(GAPS, MIN_LENS):
        eps = pd.concat([decode(p, s, gap={c: g for c in C.CAUSES}, min_len={c: ml for c in C.CAUSES})
                         for p, (s, _) in zip(lab, spans)], ignore_index=True)
        m = match(eps, gt)["per_cause"]
        for c in C.CAUSES:
            if m[c]["f1"] > best[c][0]:
                best[c] = (m[c]["f1"], g, ml)
    return dict(gap={c: v[1] for c, v in best.items()}, min_len={c: v[2] for c, v in best.items()},
                val_f1={c: v[0] for c, v in best.items()})


def tune_score_threshold(tr: Truth, steps: np.ndarray, seg: pd.DataFrame) -> dict:
    spans = runs_of_steps(steps)
    gt = clip_gt(tr.episodes, spans)
    best = (-1.0, 0.0)
    for thr in np.quantile(seg.score, np.linspace(0, 0.99, 40)):
        f = match(clip_gt(seg[seg.score >= thr], spans), gt)["macro_f1"]
        best = max(best, (f, float(thr)))
    return dict(score_thr=best[1], val_f1=best[0])


# ------------------------------------------------------------------ nạp dự đoán
def load_pred(name: str, part: str) -> dict | None:
    if name == KM_NAME:
        return dict(km=True)
    d = C.RESULTS_DIR / name
    if (d / f"pred_{part}.parquet").exists():
        return dict(segments=pd.read_parquet(d / f"pred_{part}.parquet"))
    f = d / f"pred_{part}.npz"
    if not f.exists():
        return None
    z = dict(np.load(f))
    if "n" in z and "surv" in z and "prob" not in z:            # DeepHit
        z = dict(t_anom=z["t"], n_anom=z["n"], surv=z["surv"])
    return z


def summarize(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])], dtype=float)
        if len(v):
            out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=len(v))
    return out


def evaluate(name: str, trA: Truth, trB: Truth, km: KaplanMeierByCause, val_only: bool) -> dict | None:
    pv = load_pred(name, "val")
    if pv is None:
        return None
    va = part_steps(trA, "val")
    dec = {}
    if "prob" in pv:
        dec = tune_decoder(trA, va, pv)
    elif "segments" in pv:
        dec = tune_score_threshold(trA, va, pv["segments"])
    rep = dict(name=name, decoder=dec, val=score_steps(trA, va, pv, dec, km))
    if not val_only:
        pt = load_pred(name, "test")
        if pt is not None:
            te = part_steps(trB, "test")
            rows = [score_steps(trB, b, pt, dec, km) for b in test_blocks(te)]
            rep["test_blocks"] = rows
            rep["test"] = summarize(rows)
    (C.RESULTS_DIR / name).mkdir(exist_ok=True)
    (C.RESULTS_DIR / name / ("report_val.json" if val_only else "report.json")).write_text(
        json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--names", nargs="*")
    args = ap.parse_args()
    trA, trB = Truth("A"), Truth("B")
    tr_steps = part_steps(trA, "train")
    eps = trA.episodes[np.isin(trA.episodes.t0, tr_steps) & np.isin(trA.episodes.t1, tr_steps) & ~trA.episodes.censored]
    km = KaplanMeierByCause({c: (g.t1 - g.t0 + 1).to_numpy() for c, g in eps.groupby("cause")})
    names = args.names or sorted({p.name for p in C.RESULTS_DIR.iterdir() if p.is_dir()} | {KM_NAME})
    for n in names:
        r = evaluate(n, trA, trB, km, args.val_only)
        if r is not None:
            v = r["val"]
            print(f"{n:24s} val: " + " ".join(f"{k}={v[k]:.4f}" for k in
                  ("macro_f1", "binary_pr_auc", "episode_f1", "c_index", "ibs", "mae_median") if k in v), flush=True)


if __name__ == "__main__":
    main()
