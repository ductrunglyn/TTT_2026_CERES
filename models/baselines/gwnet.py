"""Baseline: Graph WaveNet gốc (Wu et al., IJCAI 2019; github.com/nnzhan/Graph-WaveNet, MIT) — CERES trừ đi mọi
nâng cấp: một `start_conv` trên mạng + môi trường nối thẳng, đồ thị khoảng cách + tự học, không đa view, không cây
định tuyến, không FiLM. Trunk cùng kích thước CERES; đầu ra dày theo bước + hai head CERES (thay `end_conv_2`)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C
from models.baselines.common import DenseHeads, concat_inputs
from models.ceres import GraphConv, perturb_inputs


class GWNet(nn.Module):
    def __init__(self, in_dim: int, static_adj: torch.Tensor, cfg: dict | None = None):
        super().__init__()
        cfg = {**C.MODEL, **(cfg or {})}
        R, Dc, S, E, k = (cfg[x] for x in ("residual_channels", "dilation_channels", "skip_channels", "end_channels",
                                            "kernel_size"))
        self.dropout, self.blocks, self.layers = cfg["dropout"], cfg["blocks"], cfg["layers"]
        self.register_buffer("static_adj", static_adj)      # khoảng cách đối xứng ⇒ hai chiều chuyển trùng nhau
        n = static_adj.shape[0]
        self.nodevec1 = nn.Parameter(torch.randn(n, cfg["adaptive_dim"]))
        self.nodevec2 = nn.Parameter(torch.randn(cfg["adaptive_dim"], n))
        self.start_conv = nn.Conv2d(in_dim, R, kernel_size=(1, 1))
        self.filter_convs, self.gate_convs = nn.ModuleList(), nn.ModuleList()
        self.skip_convs, self.bn, self.gconv = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        receptive_field = 1
        for _ in range(self.blocks):
            additional_scope, dilation = k - 1, 1
            for _ in range(self.layers):
                self.filter_convs.append(nn.Conv2d(R, Dc, kernel_size=(1, k), dilation=dilation))
                self.gate_convs.append(nn.Conv2d(R, Dc, kernel_size=(1, k), dilation=dilation))
                self.skip_convs.append(nn.Conv2d(Dc, S, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(R))
                self.gconv.append(GraphConv(Dc, R, self.dropout, 2, cfg["gcn_order"]))
                dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        self.receptive_field = receptive_field
        self.end_conv_1 = nn.Conv2d(S, E, kernel_size=(1, 1))
        self.heads = DenseHeads(E)

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        x = self.start_conv(concat_inputs(x_net, x_env))
        supports = [self.static_adj, F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)]
        skip = 0
        for i in range(self.blocks * self.layers):
            residual = x
            x = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            s = self.skip_convs[i](x)
            skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            x = self.gconv[i](x, supports)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        return self.heads(F.relu(self.end_conv_1(F.relu(skip))))
