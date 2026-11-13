"""Baseline đơn nhiệm (đầu ra 1, đầu ra 2 qua cùng bộ giải mã): MS-TCN (Farha & Gall, CVPR 2019;
github.com/yabufarha/ms-tcn commit 33ed91c, MIT). Port `MultiStageModel` / `SingleStageModel` / `DilatedResidualLayer`.

Đổi để nhân quả: tích chập giãn nở chỉ đệm về bên trái (bản gốc đệm hai phía ⇒ nhìn tương lai). Mỗi nút một chuỗi,
không đồ thị, trọng số dùng chung cho 40 nút. 3 stage × 4 lớp (giãn nở 1, 2, 4, 8), kernel 3 ⇒ RF = 1 + 3·2·15 = 91
≤ LOOKBACK. 64 feature map, dropout 0,5 như gốc. Loss CE + 0,15·T-MSE cộng trên mọi stage (models/losses.py).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C
from models.ceres import perturb_inputs


class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation, in_channels, out_channels):
        super().__init__()
        self.pad = 2 * dilation                                 # kernel 3, chỉ đệm trái
        self.conv_dilated = nn.Conv1d(in_channels, out_channels, 3, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout()

    def forward(self, x):
        out = F.relu(self.conv_dilated(F.pad(x, (self.pad, 0))))
        return x + self.dropout(self.conv_1x1(out))


class SingleStageModel(nn.Module):
    def __init__(self, num_layers, num_f_maps, dim, num_classes):
        super().__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList([copy.deepcopy(DilatedResidualLayer(2 ** i, num_f_maps, num_f_maps))
                                     for i in range(num_layers)])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x):
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MSTCN(nn.Module):
    def __init__(self, in_dim: int, num_stages=3, num_layers=4, num_f_maps=64):
        super().__init__()
        self.stage1 = SingleStageModel(num_layers, num_f_maps, in_dim, C.N_CLASSES)
        self.stages = nn.ModuleList([copy.deepcopy(SingleStageModel(num_layers, num_f_maps, C.N_CLASSES, C.N_CLASSES))
                                     for _ in range(num_stages - 1)])
        self.receptive_field = 1 + num_stages * 2 * (2 ** num_layers - 1)

    def forward(self, x_net, x_env, parent=None) -> dict:
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        B, W, N, _ = x_net.shape
        x = torch.cat([x_net, x_env], -1).permute(0, 2, 3, 1).reshape(B * N, -1, W)    # (B·N, F, W)
        out = self.stage1(x)
        outs = [out]
        for s in self.stages:
            out = s(F.softmax(out, dim=1))
            outs.append(out)
        L = W - self.receptive_field + 1                        # chỉ giữ các bước có đủ lịch sử
        to_dense = lambda o: o[..., -L:].reshape(B, N, C.N_CLASSES, L).permute(0, 3, 1, 2)
        stages = [to_dense(o) for o in outs]
        return dict(state=stages[-1], hazard=None, stages=stages)
