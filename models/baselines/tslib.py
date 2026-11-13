"""Baseline nhóm 1 không đồ thị: TimesNet (Wu et al., ICLR 2023) và iTransformer (Liu et al., ICLR 2024).
Port từ Time-Series-Library (github.com/thuml/Time-Series-Library commit 4e938a1, MIT): DataEmbedding,
DataEmbedding_inverted, Inception_Block_V1, TimesBlock, Encoder/EncoderLayer, AttentionLayer, FullAttention và nhánh
`classification` của hai mô hình. Thay `projection` (num_class) bằng hai head CERES trên cùng vector đã làm phẳng.

Mỗi mẫu = một nút, cửa sổ 96 bước × 58 biến (mạng + môi trường), dự đoán cho BƯỚC CUỐI cửa sổ. Lưu ý giữ nguyên
từ bản gốc: TimesNet chọn chu kỳ từ biên độ FFT trung bình trên cả batch ⇒ dự đoán phụ thuộc thành phần batch; lúc
suy luận batch cố định (64 bước liền × 40 nút, theo thứ tự thời gian).
"""
from __future__ import annotations

import math
import sys
from math import sqrt
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C


# ---------------------------------------------------------------- layers/Embed.py
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        self.tokenConv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbedding(nn.Module):
    """x_mark = None (không dùng đặc trưng lịch; giờ trong ngày đã nằm trong 10 biến môi trường)."""

    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x.permute(0, 2, 1)))


# ---------------------------------------------------------------- layers/Conv_Blocks.py + models/TimesNet.py
class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6):
        super().__init__()
        self.kernels = nn.ModuleList([nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
                                      for i in range(num_kernels)])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return torch.stack([k(x) for k in self.kernels], dim=-1).mean(-1)


def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x.float(), dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, seq_len, d_model, d_ff, top_k, num_kernels):
        super().__init__()
        self.seq_len, self.k = seq_len, top_k
        self.conv = nn.Sequential(Inception_Block_V1(d_model, d_ff, num_kernels), nn.GELU(),
                                  Inception_Block_V1(d_ff, d_model, num_kernels))

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)
        res = []
        for i in range(self.k):
            period = period_list[i]
            if self.seq_len % period != 0:
                length = (self.seq_len // period + 1) * period
                out = torch.cat([x, torch.zeros(B, length - self.seq_len, N, device=x.device, dtype=x.dtype)], 1)
            else:
                length, out = self.seq_len, x
            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :self.seq_len, :])
        res = torch.stack(res, dim=-1)
        period_weight = F.softmax(period_weight, dim=1).unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        return torch.sum(res * period_weight.to(res.dtype), -1) + x


# ---------------------------------------------------------------- layers/SelfAttention_Family.py, Transformer_EncDec.py
class FullAttention(nn.Module):
    def __init__(self, attention_dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scores / sqrt(E), dim=-1))
        return torch.einsum("bhls,bshd->blhd", A, values).contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        d_keys = d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, x):
        B, L, _ = x.shape
        H = self.n_heads
        q = self.query_projection(x).view(B, L, H, -1)
        k = self.key_projection(x).view(B, L, H, -1)
        v = self.value_projection(x).view(B, L, H, -1)
        return self.out_projection(self.inner_attention(q, k, v).view(B, L, -1))


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout=0.1, activation="gelu"):
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        x = x + self.dropout(self.attention(x))
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


# ---------------------------------------------------------------- hai mô hình + head CERES
class FlatHeads(nn.Module):
    """Thay `projection` của nhánh classification: gelu → dropout → hai head trên vector làm phẳng."""

    def __init__(self, d_flat: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.state = nn.Linear(d_flat, C.N_CLASSES)
        self.hazard = nn.Linear(d_flat, len(C.CAUSES) * C.N_BINS)

    def forward(self, h):
        h = self.dropout(F.gelu(h)).reshape(h.shape[0], -1)
        return dict(state=self.state(h), hazard=self.hazard(h).view(-1, len(C.CAUSES), C.N_BINS))


class TimesNet(nn.Module):
    def __init__(self, enc_in: int, seq_len: int = C.LOOKBACK, e_layers=2, d_model=32, d_ff=32, top_k=3,
                 num_kernels=6, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.model = nn.ModuleList([TimesBlock(seq_len, d_model, d_ff, top_k, num_kernels) for _ in range(e_layers)])
        self.enc_embedding = DataEmbedding(enc_in, d_model, dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.heads = FlatHeads(d_model * seq_len, dropout)

    def forward(self, x):                                       # (B, T, C)
        enc_out = self.enc_embedding(x)
        for blk in self.model:
            enc_out = self.layer_norm(blk(enc_out))
        return self.heads(enc_out)


class ITransformer(nn.Module):
    def __init__(self, enc_in: int, seq_len: int = C.LOOKBACK, e_layers=2, d_model=128, d_ff=128, n_heads=8,
                 dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.enc_embedding = DataEmbedding_inverted(seq_len, d_model, dropout)
        self.layers = nn.ModuleList([EncoderLayer(AttentionLayer(FullAttention(dropout), d_model, n_heads), d_model,
                                                  d_ff, dropout=dropout, activation="gelu") for _ in range(e_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.heads = FlatHeads(d_model * enc_in, dropout)

    def forward(self, x):                                       # (B, T, C)
        h = self.enc_embedding(x)
        for layer in self.layers:
            h = layer(h)
        return self.heads(self.norm(h))
