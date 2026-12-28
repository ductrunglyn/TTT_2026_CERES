"""Baseline phản biện M15(ii): DCRNN (Li et al., ICLR 2018) — GRU với tích chập khuếch tán hai chiều trên đồ thị CÓ
HƯỚNG (random walk thuận D_O⁻¹W và nghịch D_I⁻¹Wᵀ, bậc K = 2). Đồ thị có hướng của WSN ở đây là cây định tuyến TĨNH
(nút cha thường gặp nhất trên train A, cạnh con → cha) — đồ thị có hướng cố định như cách DCRNN dùng mạng đường.
Bản dự đoán dày theo bước, cùng hai head CERES và cùng giao thức đầu vào: mỗi bước đầu ra chạy GRU từ trạng thái 0 trên
đúng `receptive_field` = 94 bước trước nó (nhân quả, ≤ LOOKBACK như mọi mô hình). Các cửa sổ trượt được xử lý song song
(bước s của mọi cửa sổ là một lát liền của chuỗi đầu vào)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C
from models.baselines.common import DenseHeads
from models.ceres import perturb_inputs


def random_walks(parent: np.ndarray, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    W = np.zeros((n, n), np.float32)
    for i, p in enumerate(parent):
        if p >= 1:
            W[i, p - 1] = 1.0                                   # cạnh con → cha
    fwd = W / np.maximum(W.sum(1, keepdims=True), 1.0)          # D_O⁻¹ W
    bwd = W.T / np.maximum(W.T.sum(1, keepdims=True), 1.0)      # D_I⁻¹ Wᵀ
    return torch.as_tensor(fwd), torch.as_tensor(bwd)


class DiffConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, n_sup: int, K: int):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(c_in * (1 + n_sup * K), c_out)

    def forward(self, x: torch.Tensor, sups: list[torch.Tensor]) -> torch.Tensor:   # x (M, N, C)
        out = [x]
        for P in sups:
            xk = x
            for _ in range(self.K):
                xk = torch.einsum("mn,bnc->bmc", P, xk)
                out.append(xk)
        return self.lin(torch.cat(out, -1))


class DCGRUCell(nn.Module):
    def __init__(self, c_in: int, hidden: int, n_sup: int, K: int):
        super().__init__()
        self.gate = DiffConv(c_in + hidden, 2 * hidden, n_sup, K)
        self.cand = DiffConv(c_in + hidden, hidden, n_sup, K)

    def forward(self, x, h, sups):
        r, u = torch.sigmoid(self.gate(torch.cat([x, h], -1), sups)).chunk(2, -1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), sups))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    def __init__(self, in_dim: int, parent_static: np.ndarray, hidden: int = 64, layers: int = 2, K: int = 2,
                 end: int = 256):
        super().__init__()
        fwd, bwd = random_walks(parent_static, C.N_NODES)
        self.register_buffer("P_fwd", fwd)
        self.register_buffer("P_bwd", bwd)
        self.inp = nn.Linear(in_dim, hidden)
        self.cells = nn.ModuleList([DCGRUCell(hidden, hidden, 2, K) for _ in range(layers)])
        self.end = nn.Conv2d(hidden, end, kernel_size=(1, 1))
        self.heads = DenseHeads(end)
        self.hidden = hidden
        self.receptive_field = 94                                   # như CERES (cửa sổ = 94 − 1 + 48)

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        x = self.inp(torch.cat([x_net, x_env], -1))                 # (B, W, N, H)
        B, W, N, _ = x.shape
        rf = self.receptive_field
        L = W - rf + 1
        sups = [self.P_fwd.to(x.dtype), self.P_bwd.to(x.dtype)]
        h = [x.new_zeros(B * L, N, self.hidden) for _ in self.cells]
        for s in range(rf):
            inp = x[:, s:s + L].reshape(B * L, N, -1)
            for i, cell in enumerate(self.cells):
                h[i] = cell(inp, h[i], sups)
                inp = h[i]
        z = inp.view(B, L, N, self.hidden).permute(0, 3, 2, 1)     # (B, H, N, L)
        return self.heads(F.relu(self.end(z)))
