"""Metric mức SỰ KIỆN: một lần bơm lỗi = (nguyên nhân, khoảng thời gian, TẬP NÚT).

Sự kiện thật: các đợt mức nút cùng `event_id` → nguyên nhân, [min t0, max t1], tập nút.
Sự kiện dự đoán: gom các đợt mức nút đã giải mã (decode/episodes.py), cùng nguyên nhân, có thời điểm bắt đầu cách
thời điểm bắt đầu đầu tiên của nhóm ≤ δ bước (δ chọn trên validation). Không gom theo "chồng thời gian" vì với CB và
BD khoảng một nửa sự kiện chồng thời gian với một sự kiện cùng nguyên nhân khác (tập nút rời nhau).

Ghép (một–một, tham lam theo IoU_t · IoU_nút giảm dần): cùng nguyên nhân, IoU thời gian ≥ t_thr VÀ IoU tập nút
(Jaccard) ≥ n_thr. Báo P / R / F1 theo nguyên nhân (macro), IoU trung bình trên cặp ghép, sai lệch đầu / cuối,
tỉ lệ sự kiện thật bị TÁCH (≥ 2 sự kiện dự đoán cùng nguyên nhân chạm vào: chồng thời gian và chung ≥ 1 nút) và tỉ lệ
sự kiện dự đoán GỘP (chạm ≥ 2 sự kiện thật cùng nguyên nhân).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

DELTAS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48)


def gt_events(ep: pd.DataFrame) -> pd.DataFrame:
    """Đợt mức nút (đã cắt theo dải đánh giá) → sự kiện thật."""
    if ep.empty:
        return pd.DataFrame(columns=["cause", "t0", "t1", "nodes"])
    g = ep.groupby("event_id")
    return pd.DataFrame(dict(cause=g.cause.first(), t0=g.t0.min(), t1=g.t1.max(),
                             nodes=g.node_id.agg(frozenset))).reset_index(drop=True)


def group_events(ep: pd.DataFrame, delta: int) -> pd.DataFrame:
    """Đợt mức nút dự đoán → sự kiện dự đoán (gom theo thời điểm bắt đầu, cùng nguyên nhân)."""
    rows = []
    for c, g in ep.groupby("cause"):
        active: list[dict] = []
        for t0, t1, n in g.sort_values(["t0", "node_id"])[["t0", "t1", "node_id"]].itertuples(index=False):
            active = [a for a in active if t0 - a["anchor"] <= delta]
            if active:
                a = min(active, key=lambda a: (n in a["nodes"], t0 - a["anchor"]))   # ưu tiên nhóm chưa có nút n
                a["nodes"].add(n)
                a["t1"] = max(a["t1"], t1)
            else:
                a = dict(anchor=t0, t0=t0, t1=t1, nodes={n}, cause=c)
                active.append(a)
                rows.append(a)
    return pd.DataFrame([dict(cause=a["cause"], t0=a["t0"], t1=a["t1"], nodes=frozenset(a["nodes"])) for a in rows],
                        columns=["cause", "t0", "t1", "nodes"])


def _node_matrix(nodes) -> np.ndarray:
    m = np.zeros((len(nodes), C.N_NODES), np.float32)
    for i, s in enumerate(nodes):
        m[i, [n - 1 for n in s]] = 1.0
    return m


def _pairs(P: pd.DataFrame, G: pd.DataFrame):
    """IoU thời gian, giao tập nút, IoU tập nút giữa mọi cặp (dự đoán × thật)."""
    ps, pe = P.t0.to_numpy()[:, None], P.t1.to_numpy()[:, None]
    gs, ge = G.t0.to_numpy()[None], G.t1.to_numpy()[None]
    inter_t = np.clip(np.minimum(pe, ge) - np.maximum(ps, gs) + 1, 0, None)
    tiou = inter_t / (np.maximum(pe, ge) - np.minimum(ps, gs) + 1)
    mp, mg = _node_matrix(P.nodes), _node_matrix(G.nodes)
    inter_n = mp @ mg.T
    niou = inter_n / (mp.sum(1)[:, None] + mg.sum(1)[None] - inter_n)
    return tiou, inter_t, inter_n, niou


def match_events(P: pd.DataFrame, G: pd.DataFrame, t_thr: float = 0.5, n_thr: float = 0.5,
                 by_cause: bool = True) -> dict:
    groups = [(c, P[P.cause == c], G[G.cause == c]) for c in C.CAUSES] if by_cause else [("all", P, G)]
    per, tious, nious, d0, d1 = {}, [], [], [], []
    frag_n = frag_d = merge_n = merge_d = 0
    tp_all = np_all = ng_all = 0
    for c, p, g in groups:
        tp = 0
        if len(p) and len(g):
            tiou, inter_t, inter_n, niou = _pairs(p, g)
            ok = (tiou >= t_thr) & (niou >= n_thr if n_thr > 0 else inter_n > 0)
            score = tiou * niou
            used_p, used_g = set(), set()
            for i, j in sorted(zip(*np.nonzero(ok)), key=lambda ij: -score[ij]):
                if i in used_p or j in used_g:
                    continue
                used_p.add(i), used_g.add(j)
                tp += 1
                tious.append(tiou[i, j]), nious.append(niou[i, j])
                d0.append(int(p.t0.iat[i] - g.t0.iat[j])), d1.append(int(p.t1.iat[i] - g.t1.iat[j]))
            touch = (inter_t > 0) & (inter_n > 0)
            frag_n += int((touch.sum(0) >= 2).sum())
            merge_n += int((touch.sum(1) >= 2).sum())
            merge_d += int((touch.sum(1) >= 1).sum())
        frag_d += len(g)
        prec, rec = tp / max(len(p), 1), tp / max(len(g), 1)
        per[c] = dict(n_pred=len(p), n_gt=len(g), precision=prec, recall=rec,
                      f1=0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
        tp_all, np_all, ng_all = tp_all + tp, np_all + len(p), ng_all + len(g)
    out = dict(per_cause=per, macro_f1=float(np.mean([v["f1"] for v in per.values()])),
               macro_p=float(np.mean([v["precision"] for v in per.values()])),
               macro_r=float(np.mean([v["recall"] for v in per.values()])),
               micro_f1=2 * tp_all / max(np_all + ng_all, 1),
               mean_tiou=float(np.mean(tious)) if tious else None, mean_node_iou=float(np.mean(nious)) if nious else None,
               start_err=float(np.median(d0)) if d0 else None, end_err=float(np.median(d1)) if d1 else None,
               frag_rate=frag_n / max(frag_d, 1), merge_rate=merge_n / max(merge_d, 1))
    return out
