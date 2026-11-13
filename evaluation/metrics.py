"""Metric cho đầu ra 1 (phân lớp theo bước) và đầu ra 3 (thời gian còn lại) + baseline Kaplan–Meier theo tuổi."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

EDGES = np.asarray(C.HAZARD_EDGES, dtype=np.float64)


def classification(y: np.ndarray, prob: np.ndarray) -> dict:
    """y (M,) có thể chứa IGNORE; prob (M, 6)."""
    keep = y != C.IGNORE
    y, prob = y[keep], prob[keep]
    pred = prob.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=range(C.N_CLASSES), zero_division=0)
    pr = {c: float(average_precision_score(y == i, prob[:, i])) for i, c in enumerate(C.CLASSES) if (y == i).any()}
    return dict(macro_f1=float(f1.mean()), macro_p=float(p.mean()), macro_r=float(r.mean()),
                f1={c: float(v) for c, v in zip(C.CLASSES, f1)}, p={c: float(v) for c, v in zip(C.CLASSES, p)},
                r={c: float(v) for c, v in zip(C.CLASSES, r)}, pr_auc=pr,
                binary_pr_auc=float(average_precision_score(y > 0, 1 - prob[:, 0])))


def expected_remaining(surv: np.ndarray) -> np.ndarray:
    """Diện tích dưới hàm sống sót bậc thang trên lưới edge (≈ E[T_rem] cắt ở 72)."""
    widths = np.diff(EDGES)                                         # K−2
    return EDGES[0] + (surv[:, :len(widths)] * widths).sum(1)


def median_from_surv(surv: np.ndarray) -> np.ndarray:
    edges = np.append(EDGES, C.MAX_EPISODE + 1)
    below = surv[:, :len(edges)] <= 0.5
    idx = np.where(below.any(1), below.argmax(1), len(edges) - 1)
    return edges[idx]


def c_index(risk: np.ndarray, t: np.ndarray, event: np.ndarray, n_pairs: int = 400_000) -> float:
    """C-index Harrell ước lượng trên cặp ngẫu nhiên (seed 42): cặp so được khi T_i < T_j và i không kiểm duyệt;
    đúng khi risk_i > risk_j (risk cao = kết thúc sớm), hoà tính 0,5."""
    rng = np.random.default_rng(C.SEED)
    i, j = rng.integers(0, len(t), n_pairs), rng.integers(0, len(t), n_pairs)
    ok = (t[i] < t[j]) & event[i]
    i, j = i[ok], j[ok]
    if len(i) == 0:
        return float("nan")
    return float(((risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])).mean())


def survival(surv: np.ndarray, t_rem: np.ndarray, censored: np.ndarray) -> dict:
    """surv (M, K) = P(T_rem > edge_k); t_rem (M,) ≥ 1; censored (M,) — chỉ ở cuối khối nên bỏ khỏi Brier tại h ≥ c."""
    event = ~censored
    exp_rem = expected_remaining(surv)
    med = median_from_surv(surv)
    brier, horizon = [], {}
    for k, h in enumerate(EDGES):
        known = event | (t_rem > h)                                # biết chắc đợt đã / chưa kết thúc trong h bước
        ended = (t_rem[known] <= h).astype(float)
        brier.append(np.mean((1 - ended - surv[known, k]) ** 2))
        horizon[f"brier_h{int(h)}"] = float(brier[-1])
        # AUC(h): điểm 1 − S(h) phân biệt "kết thúc trong h bước" với "còn kéo dài quá h bước"
        horizon[f"auc_h{int(h)}"] = float(roc_auc_score(ended, 1 - surv[known, k])) if 0 < ended.mean() < 1 else None
    unc = event & (t_rem <= C.MAX_EPISODE)
    return dict(c_index=c_index(-exp_rem, t_rem, event), ibs=float(np.mean(brier)),
                mae_median=float(np.abs(med[unc] - t_rem[unc]).mean()), n=int(len(t_rem)), **horizon)


class KaplanMeierByCause:
    """S(h | nguyên nhân c, tuổi a) = P(D ≥ a + h) / P(D ≥ a), D = thời lượng đợt c trên TRAIN.
    Nhìn tuổi thật của đợt (oracle) — là sàn so sánh cho đầu ra 3, không phải mô hình triển khai được."""

    def __init__(self, durations: dict[str, np.ndarray]):
        self.G = {}
        for c, d in durations.items():
            d = np.asarray(d)
            x = np.arange(0, max(d.max(), C.MAX_EPISODE) + C.MAX_EPISODE + 2)
            self.G[c] = (d[None] >= x[:, None]).mean(1)              # G(x) = P(D ≥ x)

    def __call__(self, cause: np.ndarray, age: np.ndarray) -> np.ndarray:
        out = np.zeros((len(age), len(EDGES)))
        for c in np.unique(cause):
            m = cause == c
            G = self.G[C.CAUSES[c]]
            a = np.minimum(age[m], len(G) - 1)
            idx = np.minimum(a[:, None] + EDGES[None].astype(int), len(G) - 1)
            out[m] = G[idx] / np.maximum(G[a][:, None], 1e-12)
        return out
