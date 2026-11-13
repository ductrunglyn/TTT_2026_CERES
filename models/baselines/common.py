"""Phần dùng chung cho baseline nhóm 1 (thay backbone, giữ nguyên hai head của CERES)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C


class DenseHeads(nn.Module):
    """Hai head của CERES trên biểu diễn z (B, E, N, L): trạng thái 6 lớp + hazard 5 nguyên nhân × K bin."""

    def __init__(self, d_in: int, with_hazard: bool = True):
        super().__init__()
        self.state = nn.Conv2d(d_in, C.N_CLASSES, kernel_size=(1, 1))
        self.hazard = nn.Conv2d(d_in, len(C.CAUSES) * C.N_BINS, kernel_size=(1, 1)) if with_hazard else None

    def forward(self, z: torch.Tensor) -> dict:
        Bsz, _, N, L = z.shape
        out = dict(state=self.state(z).permute(0, 3, 2, 1))
        out["hazard"] = (None if self.hazard is None else
                         self.hazard(z).view(Bsz, len(C.CAUSES), C.N_BINS, N, L).permute(0, 4, 3, 1, 2))
        return out


def concat_inputs(x_net: torch.Tensor, x_env: torch.Tensor) -> torch.Tensor:
    """Baseline nhận mạng + môi trường nối thẳng (cách dùng biến phụ thông thường), layout (B, F, N, W)."""
    return torch.cat([x_net, x_env], dim=-1).permute(0, 3, 2, 1)
