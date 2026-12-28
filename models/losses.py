"""Loss hai head + tiện ích hazard rời rạc (logistic hazard — Gensheimer & Narasimhan 2019, Nnet-survival).

Thời gian còn lại T_rem ≥ 1 rơi vào bin k khi edge[k−1] < T_rem ≤ edge[k] (bin cuối: T_rem > 72).
    Sự kiện ở bin k*          : −Σ_{j<k*} log(1 − h_j) − log h_{k*}
    Kiểm duyệt, biết T_rem ≥ c : −Σ_{j<bin(c)} log(1 − h_j)
    S_k = P(T_rem > edge[k]) = Π_{j≤k} (1 − h_j)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C


def bin_index(t_rem: torch.Tensor) -> torch.Tensor:
    edges = torch.as_tensor(C.HAZARD_EDGES, device=t_rem.device, dtype=t_rem.dtype)
    return torch.searchsorted(edges, t_rem.contiguous(), right=False)            # 0..N_BINS−1


def hazard_nll(logits: torch.Tensor, t_rem: torch.Tensor, censored: torch.Tensor) -> torch.Tensor:
    """logits (M, K) của ĐÚNG nguyên nhân mỗi mẫu; t_rem (M,) ≥ 1; censored (M,). Trả loss trung bình."""
    k = bin_index(t_rem)
    ar = torch.arange(logits.shape[-1], device=logits.device)[None]
    survive = (ar < k[:, None]).float()                                          # các bin đã vượt qua
    ll = (F.logsigmoid(-logits) * survive).sum(-1)
    ev = logits.gather(1, k[:, None])[:, 0]
    ll = ll + torch.where(censored, torch.zeros_like(ev), F.logsigmoid(ev))
    return -ll.mean()


def survival_curve(logits: torch.Tensor) -> torch.Tensor:
    """(…, K) logit hazard → (…, K) S_k = P(T_rem > edge[k]); phần tử cuối là P(T_rem > ∞) ≈ 0 không dùng."""
    return torch.cumprod(torch.sigmoid(-logits.float()), dim=-1)


def median_remaining(surv: torch.Tensor) -> torch.Tensor:
    """Trung vị thời gian còn lại: edge nhỏ nhất có S ≤ 0,5; không có ⇒ 73 (> 72)."""
    edges = torch.as_tensor(C.HAZARD_EDGES + (C.MAX_EPISODE + 1,), device=surv.device, dtype=torch.float32)
    below = surv <= 0.5
    first = torch.where(below.any(-1), below.float().argmax(-1), torch.full(surv.shape[:-1], surv.shape[-1] - 1,
                                                                             device=surv.device))
    return edges[first]


def class_weights(y, n_classes: int = C.N_CLASSES) -> torch.Tensor:
    """Trọng số lớp ∝ tần suất^(−1/2), chuẩn hoá để trung bình theo mẫu bằng 1."""
    y = torch.as_tensor(y)
    cnt = torch.bincount(y[y >= 0].flatten(), minlength=n_classes).double()
    w = cnt.clamp(min=1) ** -0.5
    w = w / (w * cnt).sum() * cnt.sum()
    return w.float()


def tmse(stage_logits: torch.Tensor) -> torch.Tensor:
    """Loss làm mượt T-MSE của MS-TCN (Farha & Gall 2019): MSE log-softmax giữa hai bước kề nhau, cắt ở 16.
    stage_logits (B, L, N, 6)."""
    lp = F.log_softmax(stage_logits.float(), dim=-1)
    return torch.clamp((lp[:, 1:] - lp[:, :-1].detach()) ** 2, min=0, max=16).mean()


def ceres_loss(out: dict, batch: dict, cls_w: torch.Tensor, lambda_surv: float,
               lambda_state: float = 1.0) -> tuple[torch.Tensor, dict]:
    """L = λ_state·CE(trạng thái) + λ_surv·NLL_hazard. Mô hình không có head hazard (MS-TCN) ⇒ chỉ CE.
    out["stages"] (nếu có, MS-TCN): CE + 0,15·T-MSE cộng trên mọi stage như bài gốc."""
    y = batch["y"]
    yf = y.flatten()
    zero = out["state"].sum() * 0.0
    if lambda_state > 0:
        stages = out.get("stages", [out["state"]])
        l_state = sum(F.cross_entropy(s.flatten(0, 2).float(), yf, weight=cls_w, ignore_index=C.IGNORE)
                      + (0.15 * tmse(s) if "stages" in out else 0.0) for s in stages)
    else:
        l_state = zero
    for w_aux, s in out.get("aux_states", []):                                 # CE phụ (HiFiNet, chỉ khi huấn luyện)
        l_state = l_state + w_aux * F.cross_entropy(s.flatten(0, 2).float(), yf, weight=cls_w, ignore_index=C.IGNORE)
    anom = y > 0
    if out.get("hazard") is not None and lambda_surv > 0 and anom.any():
        cause = y[anom] - 1                                                    # 0..4
        logits = out["hazard"][anom][torch.arange(int(anom.sum()), device=y.device), cause].float()
        l_surv = hazard_nll(logits, batch["t_rem"][anom], batch["censored"][anom])
    else:
        l_surv = zero
    total = lambda_state * l_state + lambda_surv * l_surv
    return total, dict(state=float(l_state.detach()), surv=float(l_surv.detach()))
