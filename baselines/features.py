"""Đặc trưng cửa sổ thủ công cho baseline không học sâu (HGB, DeepHit): với mỗi nút–bước t, trên 58 biến đã chuẩn
hoá (mạng + môi trường): giá trị tại t, trung bình và độ lệch chuẩn trên 12 và 96 bước gần nhất (≤ LOOKBACK),
chênh lệch so với 12 bước trước ⇒ 58 × 6 = 348 đặc trưng. Chỉ dùng quá khứ (nhân quả)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

WINDOWS = (12, C.LOOKBACK)


class FeatureMaker:
    def __init__(self, data):
        x = np.concatenate([data.x_net.cpu().numpy(), data.x_env.cpu().numpy()], -1).astype(np.float64)  # (T, N, F)
        self.x = x.astype(np.float32)
        zero = np.zeros((1,) + x.shape[1:])
        self.cs1 = np.concatenate([zero, np.cumsum(x, 0)])
        self.cs2 = np.concatenate([zero, np.cumsum(x ** 2, 0)])
        self.n_feat = x.shape[-1] * (2 + 2 * len(WINDOWS))

    def __call__(self, t: np.ndarray, n: np.ndarray) -> np.ndarray:
        """t, n: chỉ số bước và chỉ số nút (cùng độ dài) → (M, 348) float32. Yêu cầu t ≥ LOOKBACK − 1."""
        cur = self.x[t, n]
        parts = [cur]
        for w in WINDOWS:
            s1 = self.cs1[t + 1, n] - self.cs1[t + 1 - w, n]
            s2 = self.cs2[t + 1, n] - self.cs2[t + 1 - w, n]
            mu = s1 / w
            parts += [mu.astype(np.float32), np.sqrt(np.maximum(s2 / w - mu ** 2, 0)).astype(np.float32)]
        parts.append(cur - self.x[t - 12, n])
        return np.concatenate(parts, 1)

    def grid(self, steps: np.ndarray) -> np.ndarray:
        """Mọi nút tại các bước `steps` → (len(steps)·N, 348), thứ tự (bước, nút)."""
        N = self.x.shape[1]
        return self(np.repeat(steps, N), np.tile(np.arange(N), len(steps)))
