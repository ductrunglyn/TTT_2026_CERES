"""Baseline: STGCN (Yu, Yin & Zhu, IJCAI 2018), viết lại từ bài báo (không chép code LGPL của bản PyTorch tham khảo).

Cấu trúc "TGTND TGTND TNFF" như bài gốc: hai khối ST-Conv (tích chập thời gian có cổng GLU → tích chập đồ thị
Chebyshev bậc Ks − 1 + ReLU → tích chập thời gian GLU → LayerNorm(nút, kênh) → dropout), rồi khối đầu ra (tích chập
thời gian kernel Ko → LayerNorm → FC → ReLU) và hai head CERES thay FC cuối.
Mặc định: Kt = 3, Ks = 3, kênh [64, 16, 64], đầu ra 128, dropout 0,5; n_his = 96 ⇒ Ko = 96 − 2·2·(Kt − 1) = 88,
RF = 96. Tích chập thời gian không đệm ⇒ đưa cửa sổ W ≥ 96 cho L = W − 95 đầu ra, tương đương trượt bước 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C
from models.baselines.common import DenseHeads, concat_inputs
from models.ceres import perturb_inputs


class Align(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_in, self.c_out = c_in, c_out
        self.proj = nn.Conv2d(c_in, c_out, 1) if c_in > c_out else None

    def forward(self, x):                                       # (B, C, T, N)
        if self.c_in > self.c_out:
            return self.proj(x)
        if self.c_in < self.c_out:
            return F.pad(x, (0, 0, 0, 0, 0, self.c_out - self.c_in))
        return x


class TemporalGLU(nn.Module):
    """(P + x_in) ⊙ σ(Q), [P Q] = conv thời gian kernel Kt (không đệm)."""

    def __init__(self, Kt: int, c_in: int, c_out: int):
        super().__init__()
        self.Kt, self.align = Kt, Align(c_in, c_out)
        self.conv = nn.Conv2d(c_in, 2 * c_out, kernel_size=(Kt, 1))

    def forward(self, x):
        x_in = self.align(x)[:, :, self.Kt - 1:, :]
        p, q = self.conv(x).chunk(2, dim=1)
        return (p + x_in) * torch.sigmoid(q)


class ChebConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, Ks: int, lap: torch.Tensor):
        super().__init__()
        self.Ks = Ks
        self.register_buffer("lap", lap)
        self.weight = nn.Parameter(torch.empty(Ks, c_in, c_out))
        self.bias = nn.Parameter(torch.zeros(c_out))
        nn.init.xavier_uniform_(self.weight.view(Ks * c_in, c_out))

    def forward(self, x):                                       # (B, C, T, N)
        x = x.permute(0, 2, 3, 1)                               # (B, T, N, C)
        xs = [x]
        if self.Ks > 1:
            xs.append(torch.einsum("hi,btic->bthc", self.lap, x))
        for _ in range(2, self.Ks):
            xs.append(2 * torch.einsum("hi,btic->bthc", self.lap, xs[-1]) - xs[-2])
        out = torch.einsum("btkhi,kij->bthj", torch.stack(xs, 2), self.weight) + self.bias
        return out.permute(0, 3, 1, 2)                          # (B, C, T, N)


class STConvBlock(nn.Module):
    def __init__(self, Kt, Ks, n_vertex, c_in, channels, lap, droprate):
        super().__init__()
        self.t1 = TemporalGLU(Kt, c_in, channels[0])
        self.align = Align(channels[0], channels[1])
        self.g = ChebConv(channels[1], channels[1], Ks, lap)
        self.t2 = TemporalGLU(Kt, channels[1], channels[2])
        self.ln = nn.LayerNorm([n_vertex, channels[2]], eps=1e-12)
        self.drop = nn.Dropout(droprate)

    def forward(self, x):
        x = self.t1(x)
        x = F.relu(self.g(self.align(x)))
        x = self.t2(x)
        x = self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.drop(x)


class STGCN(nn.Module):
    def __init__(self, in_dim: int, lap: torch.Tensor, Kt=3, Ks=3, n_his=C.LOOKBACK, droprate=0.5,
                 block_channels=((64, 16, 64), (64, 16, 64)), end_channels=128):
        super().__init__()
        n = lap.shape[0]
        blocks, c = [], in_dim
        for ch in block_channels:
            blocks.append(STConvBlock(Kt, Ks, n, c, ch, lap, droprate))
            c = ch[-1]
        self.st_blocks = nn.Sequential(*blocks)
        self.Ko = n_his - len(block_channels) * 2 * (Kt - 1)
        self.out_t = TemporalGLU(self.Ko, c, end_channels)
        self.out_ln = nn.LayerNorm([n, end_channels], eps=1e-12)
        self.fc1 = nn.Linear(end_channels, end_channels)
        self.receptive_field = n_his
        self.heads = DenseHeads(end_channels)

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        x = concat_inputs(x_net, x_env).permute(0, 1, 3, 2)     # (B, F, W, N)
        x = self.out_t(self.st_blocks(x))                        # (B, E, L, N)
        x = self.out_ln(x.permute(0, 2, 3, 1))                   # (B, L, N, E)
        z = F.relu(self.fc1(x)).permute(0, 3, 2, 1)              # (B, E, N, L)
        return self.heads(z)
