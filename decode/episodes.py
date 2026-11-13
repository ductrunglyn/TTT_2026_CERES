"""Đầu ra 2 — giải mã đợt bất thường từ nhãn dự đoán theo bước (không học) + so khớp với đợt thật.

Mỗi nút, mỗi nguyên nhân c: đoạn liền có nhãn c → nối khe ≤ gap_c bước → bỏ đoạn ngắn hơn min_len_c bước.
So khớp: cùng nút, cùng nguyên nhân, IoU thời gian ≥ 0,5, ghép một–một tham lam theo IoU giảm dần
(giống đánh giá temporal action localization).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

DEFAULT_GAP, DEFAULT_MIN_LEN = 2, 3                 # đợt thật ngắn nhất 3 bước


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn liền [s, e] (đóng) của mảng bool 1-D."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def decode(pred: np.ndarray, t_offset: int = 0, gap: dict | None = None, min_len: dict | None = None) -> pd.DataFrame:
    """pred (T, N) chỉ số lớp → bảng đợt (node_id, cause, t0, t1) với t theo chỉ số bước của khối (+ t_offset)."""
    gap, min_len = gap or {}, min_len or {}
    rows = []
    for n in range(pred.shape[1]):
        for ci, c in enumerate(C.CAUSES, start=1):
            segs = runs_of(pred[:, n] == ci)
            merged: list[list[int]] = []
            for s, e in segs:
                if merged and s - merged[-1][1] - 1 <= gap.get(c, DEFAULT_GAP):
                    merged[-1][1] = e
                else:
                    merged.append([s, e])
            for s, e in merged:
                if e - s + 1 >= min_len.get(c, DEFAULT_MIN_LEN):
                    rows.append((n + 1, c, s + t_offset, e + t_offset))
    return pd.DataFrame(rows, columns=["node_id", "cause", "t0", "t1"])


def match(pred: pd.DataFrame, gt: pd.DataFrame, iou_thr: float = 0.5) -> dict:
    out, per = {}, {}
    tp_all = np_all = ng_all = 0
    d_start, d_end = [], []
    for c in C.CAUSES:
        tp = 0
        p_c, g_c = pred[pred.cause == c], gt[gt.cause == c]
        for n, gp in p_c.groupby("node_id"):
            gg = g_c[g_c.node_id == n]
            if gg.empty:
                continue
            ps, pe = gp.t0.to_numpy()[:, None], gp.t1.to_numpy()[:, None]
            gs, ge = gg.t0.to_numpy()[None], gg.t1.to_numpy()[None]
            inter = np.clip(np.minimum(pe, ge) - np.maximum(ps, gs) + 1, 0, None)
            iou = inter / (np.maximum(pe, ge) - np.minimum(ps, gs) + 1)
            used_p, used_g = set(), set()
            for i, j in sorted(zip(*np.nonzero(iou >= iou_thr)), key=lambda ij: -iou[ij]):
                if i in used_p or j in used_g:
                    continue
                used_p.add(i), used_g.add(j)
                tp += 1
                d_start.append(int(ps[i, 0] - gs[0, j]))
                d_end.append(int(pe[i, 0] - ge[0, j]))
        prec = tp / max(len(p_c), 1)
        rec = tp / max(len(g_c), 1)
        per[c] = dict(n_pred=len(p_c), n_gt=len(g_c), precision=prec, recall=rec,
                      f1=0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
        tp_all, np_all, ng_all = tp_all + tp, np_all + len(p_c), ng_all + len(g_c)
    out["per_cause"] = per
    out["macro_f1"] = float(np.mean([v["f1"] for v in per.values()]))
    out["micro_f1"] = 2 * tp_all / max(np_all + ng_all, 1)
    out["start_error_median"] = float(np.median(d_start)) if d_start else None    # dương = phát hiện trễ
    out["end_error_median"] = float(np.median(d_end)) if d_end else None
    return out


def clip_gt(episodes: pd.DataFrame, spans: list[tuple[int, int]]) -> pd.DataFrame:
    """Đợt thật cắt theo các dải được đánh giá [s, e)."""
    parts = []
    for s, e in spans:
        g = episodes[(episodes.t1 >= s) & (episodes.t0 < e)].copy()
        g["t0"], g["t1"] = g.t0.clip(lower=s), g.t1.clip(upper=e - 1)
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else episodes.iloc[:0]
