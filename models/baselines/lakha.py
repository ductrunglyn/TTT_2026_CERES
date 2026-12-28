"""Baseline phản biện M15(iii): STGNN của Lakha và cộng sự (MERL TR2026-059, ICC Workshops 2026), dạng THÍCH NGHI
CÓ GIÁM SÁT.

Theo bài gốc (Mục III):
  * Mỗi lát thời gian là một ảnh chụp đồ thị CÓ HƯỚNG dựng từ chặng kế tiếp: cạnh (u → v) khi u gửi / chuyển tiếp gói
    tới v. Ở đây: cạnh con → cha theo parent_t của chính bước đó (cùng nguồn với cây định tuyến của CERES).
  * Thuộc tính cạnh = lưu lượng chuyển tiếp + chất lượng liên kết. Ở đây: 12 kênh của view liên kết của nút con
    (tx_attempts, successful_deliveries, rssi, snr, pdr, etx, …) — chính là số đo của liên kết con → cha.
  * Khối không–thời gian dùng chung: (a) tích chập thời gian 1-D nhân quả, giãn cho từng thực thể (nút và cạnh);
    (b) n lớp truyền tin GAT trên G_k, mỗi nút nhận tin từ N⁻(v) = các nút có cạnh hướng VÀO v (tức các nút con), tin
    gồm biểu diễn nút gửi, nút nhận và cạnh; (c) bộ mã hoá thời gian của nút (LSTM — biến thể tốt nhất của bài,
    GAT+LSTM) gom h biểu diễn gần nhất trong cửa sổ.
  * Siêu tham số của bài: dropout 0,1; 2–8 đầu chú ý; h tốt nhất 12–24 lát; lr 1e-3 / 5e-4; weight decay 5e-4.
Thay đổi để thích nghi có giám sát (như yêu cầu của phản biện): bỏ head dự báo / tái dựng và mất mát Gaussian NLL không
giám sát, thay bằng hai head của CERES (trạng thái 6 lớp + hazard) và cùng mất mát / điều chuẩn / giao thức như mọi
baseline. Phần chuẩn hoá đặc trưng theo cỡ tập tổ tiên của bài gốc không áp dụng (đầu vào đã chuẩn hoá chung như mọi mô
hình). Bộ mã hoá cạnh (chỉ phục vụ head dự báo cạnh) bị bỏ vì không còn head đó.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C
from models.baselines.common import DenseHeads
from models.ceres import perturb_inputs

LINK_SLICE = (len(C.VIEWS["routing"]), len(C.VIEWS["routing"]) + len(C.VIEWS["link"]))   # vị trí view liên kết trong x_net


class CausalTCN(nn.Module):
    """Tích chập 1-D nhân quả, giãn, có phần dư; áp riêng từng thực thể (layout (B, C, N, W))."""

    def __init__(self, d: int, kernel: int = 3, dilations=(1, 2), dropout: float = 0.1):
        super().__init__()
        self.k, self.dil = kernel, dilations
        self.convs = nn.ModuleList([nn.Conv2d(d, d, (1, kernel), dilation=(1, r)) for r in dilations])
        self.drop = nn.Dropout(dropout)
        self.rf = 1 + (kernel - 1) * sum(dilations)

    def forward(self, x):
        for conv, r in zip(self.convs, self.dil):
            x = x + self.drop(F.relu(conv(F.pad(x, ((self.k - 1) * r, 0)))))
        return x


class DirectedGAT(nn.Module):
    """Một lớp GAT trên đồ thị có hướng theo bước: nút v nhận tin từ chính nó và các nút u có parent(u) = v.
    Logit chú ý e_vu = LeakyReLU(a_dst·W h_v + a_src·W h_u + a_e·W_e e_u); tin = W h_u + W_e e_u (cạnh u → cha)."""

    def __init__(self, d: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.We = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_e = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, mask):                 # h, e (M, N, d) · mask (M, N_dst, N_src) bool
        M, N, _ = h.shape
        wh = self.W(h).view(M, N, self.h, self.dh)
        we = self.We(e).view(M, N, self.h, self.dh)
        s_src = (wh * self.a_src).sum(-1) + (we * self.a_e).sum(-1)          # (M, N, H) theo nút gửi
        s_dst = (wh * self.a_dst).sum(-1)                                     # (M, N, H) theo nút nhận
        logit = F.leaky_relu(s_dst.unsqueeze(2) + s_src.unsqueeze(1), 0.2)   # (M, N_dst, N_src, H)
        logit = logit.float().masked_fill(~mask.unsqueeze(-1), float("-inf"))
        att = self.drop(torch.softmax(logit, dim=2)).to(h.dtype)
        msg = wh + we                                                         # (M, N_src, H, dh)
        out = torch.einsum("mvuh,muhd->mvhd", att, msg).reshape(M, N, -1)
        return self.norm(h + self.drop(F.elu(out)))


class LakhaSTGNN(nn.Module):
    def __init__(self, in_dim: int, d: int = 64, heads: int = 4, gnn_layers: int = 2, h_window: int = 24,
                 end: int = 256, dropout: float = 0.1):
        super().__init__()
        n_link = LINK_SLICE[1] - LINK_SLICE[0]
        self.node_in = nn.Linear(in_dim, d)
        self.edge_in = nn.Linear(n_link, d)
        self.tcn_node = CausalTCN(d, dropout=dropout)
        self.tcn_edge = CausalTCN(d, dropout=dropout)
        self.gnn = nn.ModuleList([DirectedGAT(d, heads, dropout) for _ in range(gnn_layers)])
        self.temp_enc = nn.LSTM(d, d, batch_first=True)
        self.end = nn.Conv2d(d, end, kernel_size=(1, 1))
        self.heads = DenseHeads(end)
        self.h_window = h_window
        self.receptive_field = self.tcn_node.rf + h_window - 1

    def forward(self, x_net, x_env, parent) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        B, W, N, _ = x_net.shape
        hn = self.node_in(torch.cat([x_net, x_env], -1)).permute(0, 3, 2, 1)           # (B, d, N, W)
        he = self.edge_in(x_net[..., LINK_SLICE[0]:LINK_SLICE[1]]).permute(0, 3, 2, 1)
        hn = self.tcn_node(hn).permute(0, 3, 2, 1).reshape(B * W, N, -1)               # (B·W, N, d)
        he = self.tcn_edge(he).permute(0, 3, 2, 1).reshape(B * W, N, -1)
        # mặt nạ cạnh có hướng con → cha cho từng bước: mask[v, u] = (parent(u) = v) hoặc u = v
        par = parent.reshape(B * W, N).long()
        dst = torch.where(par >= 1, par - 1, torch.full_like(par, N))                   # sink / không tuyến → cột giả
        mask = torch.zeros(B * W, N + 1, N, dtype=torch.bool, device=x_net.device)
        mask.scatter_(1, dst.unsqueeze(1), True)
        mask = mask[:, :N] | torch.eye(N, dtype=torch.bool, device=x_net.device)
        for layer in self.gnn:
            hn = layer(hn, he, mask)
        hn = hn.view(B, W, N, -1)
        L = W - self.receptive_field + 1
        # LSTM nút trên đúng h_window biểu diễn gần nhất của mỗi bước đầu ra
        win = hn[:, W - L - self.h_window + 1:].unfold(1, self.h_window, 1)            # khung nhìn (B, L, N, d, h)
        gs = []
        for a in range(0, L, 512):                                                       # khúc theo L: vừa bộ nhớ
            seq = win[:, a:a + 512].permute(0, 1, 2, 4, 3)
            l = seq.shape[1]
            _, (g, _) = self.temp_enc(seq.reshape(B * l * N, self.h_window, -1))
            gs.append(g[-1].view(B, l, N, -1))
        z = torch.cat(gs, 1).permute(0, 3, 2, 1)                                         # (B, d, N, L)
        return self.heads(F.relu(self.end(z)))
