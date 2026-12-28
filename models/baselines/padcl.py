"""Baseline PA-DCL (Hoang et al., ICTA 2026) dạng "cửa sổ → bước cuối", cùng khung với TimesNet / iTransformer.

Giữ nguyên bộ mã hoá hai nhánh của mã gốc (ThayToan/TTS26_ICTA_PADCL/PA_DCL.py):
  * nhánh thời gian: CNN giãn nở ba nhánh song song (giãn 1 / 2–4 / 2–4, nhân 3 / 3 / 5) trên MỌI đặc trưng, gộp
    1×1 → trung bình theo thời gian → 128;
  * nhánh vật lý: Transformer Pre-LN 3 lớp, mỗi biến cảm biến vật lý (7 biến môi trường) là một token (chiếu chuỗi
    thời gian → 64), chú ý GIỮA các biến → 128;
  * hợp nhất: nối 128 + 128 → Linear → LayerNorm → GELU → nhúng 64 chiều.
Như mọi baseline: bỏ phần học tự giám sát và chấm điểm bất thường của bản gốc, gắn hai head của CERES (trạng thái 6
lớp + hazard 5 nguyên nhân × K bin) lên nhúng 64 chiều, huấn luyện có giám sát với cùng loss, công thức chống quá khớp
và cách chọn epoch. Đầu vào: 48 biến mạng + 10 biến môi trường của CERES + đạo hàm bậc nhất của 7 biến vật lý (bản
gốc thêm đạo hàm, cờ thiếu và giờ trong ngày — hai thứ sau đã có trong 10 biến môi trường).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs import config as C

N_NET = sum(len(v) for v in C.VIEWS.values())
PHYS = [N_NET + i for i in range(7)]                    # 7 biến vật lý trong [x_net ‖ x_env]


class TemporalEncoder(nn.Module):
    def __init__(self, c_in: int, out: int = 128):
        super().__init__()
        blk = lambda k1, d1, p1, k2, d2, p2: nn.Sequential(
            nn.Conv1d(c_in, 64, k1, padding=p1, dilation=d1), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 64, k2, padding=p2, dilation=d2), nn.BatchNorm1d(64), nn.GELU())
        self.branch1, self.branch2, self.branch3 = blk(3, 1, 1, 3, 1, 1), blk(3, 2, 2, 3, 4, 4), blk(5, 2, 4, 5, 4, 8)
        self.merge = nn.Sequential(nn.Conv1d(192, 128, 1), nn.BatchNorm1d(128), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(128, out)

    def forward(self, x):                                  # (B, T, F)
        x = x.transpose(1, 2)
        return self.fc(self.merge(torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], 1)).squeeze(-1))


class PhysicsEncoder(nn.Module):
    def __init__(self, n_sensors: int, T: int, out: int = 128):
        super().__init__()
        self.feature_embedding = nn.Linear(T, 64)
        self.input_norm = nn.LayerNorm(64)
        layer = nn.TransformerEncoderLayer(64, 4, 256, 0.1, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.fc = nn.Sequential(nn.Linear(64 * n_sensors, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
                                nn.Linear(256, out))

    def forward(self, xs):                                 # (B, T, S)
        h = self.transformer(self.input_norm(self.feature_embedding(xs.transpose(1, 2))))
        return self.fc(h.flatten(1))


class PADCL(nn.Module):
    def __init__(self, enc_in: int, seq_len: int = C.LOOKBACK, emb_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.phys = PHYS
        self.temporal = TemporalEncoder(enc_in + len(PHYS), 128)
        self.physics = PhysicsEncoder(len(PHYS), seq_len, 128)
        self.fusion = nn.Sequential(nn.Linear(256, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())
        self.dropout = nn.Dropout(0.1)
        self.head_drop = nn.Dropout(dropout)
        self.state = nn.Linear(emb_dim, C.N_CLASSES)
        self.hazard = nn.Linear(emb_dim, len(C.CAUSES) * C.N_BINS)

    def forward(self, x):                                  # (B, T, C) → hai head
        p = x[..., self.phys]
        feats = torch.cat([x, F.pad(p[:, 1:] - p[:, :-1], (0, 0, 1, 0))], -1)   # + đạo hàm bậc nhất
        z = self.fusion(self.dropout(torch.cat([self.temporal(feats), self.physics(p)], 1)))
        h = self.head_drop(z)
        return dict(state=self.state(h), hazard=self.hazard(h).view(-1, len(C.CAUSES), C.N_BINS))
