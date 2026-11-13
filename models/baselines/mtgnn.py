"""Baseline: MTGNN (Wu et al., KDD 2020; github.com/nnzhan/MTGNN commit f811746, MIT). Port `gtnet` + `layer.py`.

Hai chỗ đổi để có dự đoán DÀY và NHÂN QUẢ theo bước (ghi rõ trong bài):
  1. seq_length = receptive_field. Khi đưa vào cửa sổ dài W ≥ RF, các skip conv (kernel RF − rf_j + 1) trượt và cho
     đúng L = W − RF + 1 đầu ra — tương đương chạy MTGNN gốc trên từng cửa sổ RF bước, bước trượt 1.
  2. LayerNorm gốc chuẩn hoá trên cả (kênh, nút, THỜI GIAN) của cửa sổ ⇒ đổi sang chuẩn hoá (kênh, nút) tại từng bước
     (affine theo kênh × nút như gốc) để một bước không dùng thống kê của bước khác.
Cấu hình: gcn_depth 2, subgraph 20, node_dim 40, kênh 32/32/64/128, propalpha 0,05, tanhalpha 3 (mặc định bài gốc);
4 lớp, dilation_exponential 2, kernel 7 ⇒ RF = 1 + 6·15 = 91 ≤ LOOKBACK 96.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.baselines.common import DenseHeads, concat_inputs
from models.ceres import perturb_inputs


class nconv(nn.Module):
    def forward(self, x, A):
        return torch.einsum("ncwl,vw->ncvl", (x, A)).contiguous()


class mixprop(nn.Module):
    def __init__(self, c_in, c_out, gdep, dropout, alpha):
        super().__init__()
        self.nconv = nconv()
        self.mlp = nn.Conv2d((gdep + 1) * c_in, c_out, kernel_size=(1, 1))
        self.gdep, self.dropout, self.alpha = gdep, dropout, alpha

    def forward(self, x, adj):
        adj = adj + torch.eye(adj.size(0), device=x.device)
        d = adj.sum(1)
        h = x
        out = [h]
        a = adj / d.view(-1, 1)
        for _ in range(self.gdep):
            h = self.alpha * x + (1 - self.alpha) * self.nconv(h, a)
            out.append(h)
        return self.mlp(torch.cat(out, dim=1))


class dilated_inception(nn.Module):
    def __init__(self, cin, cout, dilation_factor=2):
        super().__init__()
        self.kernel_set = [2, 3, 6, 7]
        cout = int(cout / len(self.kernel_set))
        self.tconv = nn.ModuleList([nn.Conv2d(cin, cout, (1, k), dilation=(1, dilation_factor))
                                    for k in self.kernel_set])

    def forward(self, input):
        x = [conv(input) for conv in self.tconv]
        x = [xi[..., -x[-1].size(3):] for xi in x]
        return torch.cat(x, dim=1)


class graph_constructor(nn.Module):
    def __init__(self, nnodes, k, dim, alpha=3):
        super().__init__()
        self.emb1, self.emb2 = nn.Embedding(nnodes, dim), nn.Embedding(nnodes, dim)
        self.lin1, self.lin2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.k, self.alpha = k, alpha

    def forward(self, idx):
        nodevec1 = torch.tanh(self.alpha * self.lin1(self.emb1(idx)))
        nodevec2 = torch.tanh(self.alpha * self.lin2(self.emb2(idx)))
        a = nodevec1 @ nodevec2.T - nodevec2 @ nodevec1.T
        adj = F.relu(torch.tanh(self.alpha * a))
        mask = torch.zeros_like(adj)                            # gốc: zeros float32 — đổi để chạy được dưới bf16
        s1, t1 = (adj + torch.rand_like(adj) * 0.01).topk(self.k, 1)
        mask.scatter_(1, t1, s1.fill_(1))
        return adj * mask


class StepLayerNorm(nn.Module):
    """LayerNorm trên (kênh, nút) tại từng bước, affine theo (kênh, nút)."""

    def __init__(self, channels: int, nodes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels, nodes))
        self.bias = nn.Parameter(torch.zeros(channels, nodes))

    def forward(self, x):                                       # (B, C, N, T)
        y = F.layer_norm(x.permute(0, 3, 1, 2), x.shape[1:3], self.weight, self.bias, 1e-5)
        return y.permute(0, 2, 3, 1)


class MTGNN(nn.Module):
    def __init__(self, in_dim: int, num_nodes: int, gcn_depth=2, dropout=0.3, subgraph_size=20, node_dim=40,
                 dilation_exponential=2, conv_channels=32, residual_channels=32, skip_channels=64, end_channels=128,
                 layers=4, propalpha=0.05, tanhalpha=3):
        super().__init__()
        self.dropout, self.layers = dropout, layers
        kernel_size = 7
        self.receptive_field = int(1 + (kernel_size - 1) * (dilation_exponential ** layers - 1)
                                   / (dilation_exponential - 1))
        rf = self.receptive_field
        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        self.gc = graph_constructor(num_nodes, subgraph_size, node_dim, alpha=tanhalpha)
        self.filter_convs, self.gate_convs, self.skip_convs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.gconv1, self.gconv2, self.norm = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        new_dilation = 1
        for j in range(1, layers + 1):
            rf_size_j = int(1 + (kernel_size - 1) * (dilation_exponential ** j - 1) / (dilation_exponential - 1))
            self.filter_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
            self.gate_convs.append(dilated_inception(residual_channels, conv_channels, dilation_factor=new_dilation))
            self.skip_convs.append(nn.Conv2d(conv_channels, skip_channels, kernel_size=(1, rf - rf_size_j + 1)))
            self.gconv1.append(mixprop(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
            self.gconv2.append(mixprop(conv_channels, residual_channels, gcn_depth, dropout, propalpha))
            self.norm.append(StepLayerNorm(residual_channels, num_nodes))
            new_dilation *= dilation_exponential
        self.skip0 = nn.Conv2d(in_dim, skip_channels, kernel_size=(1, rf), bias=True)
        self.skipE = nn.Conv2d(residual_channels, skip_channels, kernel_size=(1, 1), bias=True)
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1), bias=True)
        self.heads = DenseHeads(end_channels)
        self.register_buffer("idx", torch.arange(num_nodes))

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        inp = concat_inputs(x_net, x_env)                            # (B, F, N, W)
        adp = self.gc(self.idx)
        x = self.start_conv(inp)
        skip = self.skip0(F.dropout(inp, self.dropout, training=self.training))
        for i in range(self.layers):
            residual = x
            x = torch.tanh(self.filter_convs[i](x)) * torch.sigmoid(self.gate_convs[i](x))
            x = F.dropout(x, self.dropout, training=self.training)
            skip = self.skip_convs[i](x) + skip
            x = self.gconv1[i](x, adp) + self.gconv2[i](x, adp.transpose(1, 0))
            x = x + residual[:, :, :, -x.size(3):]
            x = self.norm[i](x)
        skip = self.skipE(x) + skip
        return self.heads(F.relu(self.end_conv_1(F.relu(skip))))
