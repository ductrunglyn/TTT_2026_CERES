"""Bản Python (numpy, vectơ hoá vòng trong) của extension C++ `nms_1d_cpu`
(actionformer_release/libs/utils/csrc/nms_cpu.cpp): cùng thuật toán, cùng thứ tự chọn (điểm cao nhất, hoà lấy
chỉ số nhỏ nhất), cùng cách loại khi điểm < min_score."""
from __future__ import annotations

import numpy as np
import torch


def nms(segs: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if segs.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    x1, x2 = segs[:, 0].numpy().astype(np.float64), segs[:, 1].numpy().astype(np.float64)
    areas = x2 - x1 + 1e-6
    order = np.argsort(-scores.numpy(), kind="stable")
    keep, alive = [], np.ones(len(order), bool)
    for _i, i in enumerate(order):
        if not alive[_i]:
            continue
        keep.append(i)
        rest = order[_i + 1:]
        inter = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        alive[_i + 1:] &= inter / (areas[i] + areas[rest] - inter) < iou_threshold
    return torch.as_tensor(np.asarray(keep, dtype=np.int64))


def softnms(segs: torch.Tensor, scores: torch.Tensor, dets: torch.Tensor, iou_threshold: float, sigma: float,
            min_score: float, method: int) -> torch.Tensor:
    n = segs.size(0)
    if n == 0:
        return torch.empty(0, dtype=torch.long)
    x1, x2 = segs[:, 0].numpy().astype(np.float64), segs[:, 1].numpy().astype(np.float64)
    sc = scores.numpy().astype(np.float64).copy()
    areas = x2 - x1 + 1e-6
    active = np.ones(n, bool)
    picked = []
    while active.any():
        cand = np.flatnonzero(active)
        m = cand[np.argmax(sc[cand])]                              # hoà ⇒ chỉ số nhỏ nhất
        dets[len(picked), 0], dets[len(picked), 1], dets[len(picked), 2] = x1[m], x2[m], sc[m]
        picked.append(m)
        active[m] = False
        rest = np.flatnonzero(active)
        if len(rest) == 0:
            break
        inter = np.maximum(0.0, np.minimum(x2[m], x2[rest]) - np.maximum(x1[m], x1[rest]))
        ovr = inter / (areas[m] + areas[rest] - inter)
        if method == 0:
            w = np.where(ovr >= iou_threshold, 0.0, 1.0)
        elif method == 1:
            w = np.where(ovr >= iou_threshold, 1 - ovr, 1.0)
        else:
            w = np.exp(-(ovr * ovr) / sigma)
        sc[rest] *= w
        active[rest[sc[rest] < min_score]] = False
    return torch.as_tensor(np.asarray(picked, dtype=np.int64))
