"""Baseline phản biện M15(iii): HiFiNet (Nguyen và cộng sự, arXiv 2511.17537, CITA 2026), dạng THÍCH NGHI CÓ GIÁM SÁT.

Theo bài gốc (Mục 3):
  * Tầng 1 — bộ phân lớp ở biên (Edge Classifier), riêng từng nút: bộ tự mã hoá LSTM xếp chồng (LSTM-SAE) trên cửa sổ
    w bước của chính nút đó; học trước bằng tái dựng rồi tinh chỉnh có giám sát; cho logit biên và nhúng H⁽⁰⁾.
    Khi suy luận chỉ dùng bộ mã hoá (bỏ nhánh tái dựng).
  * Tầng 2 — Iterative Graph Network (IGN), K vòng:
      H'⁽ᵏ⁾ = g_γ(c⁽ᵏ⁻¹⁾) ⊙ H⁽⁰⁾ + g_β(c⁽ᵏ⁻¹⁾)   (FiLM theo độ tin cậy, k > 0; H'⁽⁰⁾ = H⁽⁰⁾)
      H_G⁽ᵏ⁾ = GAT(H'⁽ᵏ⁾, A)                       (A: liên kết truyền thông hai chiều giữa các nút lân cận)
      z⁽ᵏ⁾ = f_temp(H_G⁽ᵏ⁾), c_i⁽ᵏ⁾ = max softmax(z_i⁽ᵏ⁾)   (k < K − 1)
    Đầu ra cuối của GAT cùng biểu diễn gốc H⁽⁰⁾ vào head phân lớp.
Bài KHÔNG nêu: w, cỡ ẩn, số lớp LSTM / GAT, số đầu chú ý, K, kiến trúc g_γ, g_β, f_temp, cách ghép ở head, mất mát của
IGN. Lựa chọn ở đây (ghi trong bài phản biện): LSTM 2 lớp × 64; GAT 2 lớp, 4 đầu, LayerNorm + ELU + dropout 0,1 giữa
các lớp (như bài nói "thường"); K = 3; g_γ, g_β, f_temp tuyến tính; head trên [H_G; H⁽⁰⁾] (nối); w chọn trên val.
A = cặp nút cách nhau ≤ 25 m (bán kính ứng viên nút cha của bộ mô phỏng), tĩnh, đối xứng, có tự nối.
Mất mát: hai head của CERES (trạng thái + hazard) như mọi baseline; thêm CE phụ trên logit biên (bước tinh chỉnh có giám
sát của tầng 1) và trên z⁽ᵏ⁾ (để độ tin cậy c có nghĩa), mỗi phần trọng số AUX_W, CHỈ khi huấn luyện.
Học trước tái dựng: baselines/hifinet_pretrain.py → train.py --init-from.
"""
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

AUX_W = 0.5


def neighbor_mask(block: str = "A") -> torch.Tensor:
    from data.graph import distance_kernel
    return torch.as_tensor(distance_kernel(block) > 0)          # ≤ 25 m, có tự nối (d = 0)


class GATLayer(nn.Module):
    """GAT (Veličković 2018) trên mặt nạ tĩnh, nhiều đầu, nối các đầu."""

    def __init__(self, d: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):                                  # h (M, N, d), mask (N, N) bool
        M, N, _ = h.shape
        wh = self.W(h).view(M, N, self.h, self.dh)
        logit = F.leaky_relu((wh * self.a_dst).sum(-1).unsqueeze(2) + (wh * self.a_src).sum(-1).unsqueeze(1), 0.2)
        logit = logit.float().masked_fill(~mask.view(1, N, N, 1), float("-inf"))
        att = self.drop(torch.softmax(logit, dim=2)).to(h.dtype)
        return torch.einsum("mvuh,muhd->mvhd", att, wh).reshape(M, N, -1)


class GATBlock(nn.Module):
    def __init__(self, d: int, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([GATLayer(d, heads, dropout) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + self.drop(F.elu(layer(h, mask))))
        return h


class LSTMSAE(nn.Module):
    """Bộ tự mã hoá LSTM xếp chồng: mã hoá cửa sổ → nhúng d0 (trạng thái ẩn lớp trên ở bước cuối); giải mã từ nhúng lặp
    lại theo thời gian (dùng khi học trước)."""

    def __init__(self, in_dim: int, d0: int = 64, layers: int = 2):
        super().__init__()
        self.enc = nn.LSTM(in_dim, d0, num_layers=layers, batch_first=True)
        self.dec = nn.LSTM(d0, d0, num_layers=layers, batch_first=True)
        self.out = nn.Linear(d0, in_dim)

    def encode(self, seq):                                       # (M, w, F) → (M, d0)
        _, (h, _) = self.enc(seq)
        return h[-1]

    def reconstruct(self, emb, w: int):
        y, _ = self.dec(emb.unsqueeze(1).expand(-1, w, -1).contiguous())
        return self.out(y)


class HiFiNet(nn.Module):
    def __init__(self, in_dim: int, w: int = 94, d0: int = 64, K: int = 3, gat_layers: int = 2, heads: int = 4,
                 end: int = 256, dropout: float = 0.1):
        super().__init__()
        self.sae = LSTMSAE(in_dim, d0)
        self.edge_head = nn.Linear(d0, C.N_CLASSES)
        self.film_g = nn.Linear(1, d0)
        self.film_b = nn.Linear(1, d0)
        nn.init.zeros_(self.film_g.weight); nn.init.ones_(self.film_g.bias)      # bắt đầu từ ánh xạ đồng nhất
        nn.init.zeros_(self.film_b.weight); nn.init.zeros_(self.film_b.bias)
        self.gat = GATBlock(d0, gat_layers, heads, dropout)
        self.temp = nn.Linear(d0, C.N_CLASSES)
        self.end = nn.Linear(2 * d0, end)
        self.heads = DenseHeads(end)
        self.register_buffer("adj", neighbor_mask())
        self.K, self.w = K, w
        self.receptive_field = w

    def encode_windows(self, x_net, x_env, sub: int = 256):
        """(B, W, N, F) → H⁽⁰⁾ (B, L, N, d0): mã hoá cửa sổ w bước kết thúc ở mỗi bước đầu ra. Cắt theo L thành khúc
        `sub` bước để vừa bộ nhớ khi suy luận trên khúc dài (kết quả không đổi)."""
        x = torch.cat([x_net, x_env], -1)
        B, W, N, Fd = x.shape
        L = W - self.w + 1
        win = x.unfold(1, self.w, 1)                              # khung nhìn (B, L, N, F, w), chưa chép
        outs = []
        for a in range(0, L, sub):
            seq = win[:, a:a + sub].permute(0, 1, 2, 4, 3)
            l = seq.shape[1]
            outs.append(self.sae.encode(seq.reshape(B * l * N, self.w, Fd)).view(B, l, N, -1))
        return torch.cat(outs, 1), B, L, N

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        h0, B, L, N = self.encode_windows(x_net, x_env)
        h0 = h0.reshape(B * L, N, -1)                             # H⁽⁰⁾ (B·L, N, d0)
        aux = [self.edge_head(h0)]                                # logit biên
        hp = h0
        for k in range(self.K):
            if k > 0:
                hp = self.film_g(c) * h0 + self.film_b(c)
            hg = self.gat(hp, self.adj)
            if k < self.K - 1:
                z = self.temp(hg)
                aux.append(z)
                c = torch.softmax(z.float(), -1).max(-1, keepdim=True).values.to(hg.dtype)
        e = F.relu(self.end(torch.cat([hg, h0], -1)))             # (B·L, N, end)
        out = self.heads(e.view(B, L, N, -1).permute(0, 3, 2, 1))
        if self.training:
            out["aux_states"] = [(AUX_W, a.view(B, L, N, -1)) for a in aux]
        return out
