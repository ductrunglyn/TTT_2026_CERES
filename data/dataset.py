"""Chia tập, chuẩn hoá và cắt cửa sổ trên mảng cache/<khối>/ (sinh bởi data/build_arrays.py).

Nhãn mỗi bước thuộc một trong: train / val / purge (khối A), adapt / purge / test (khối B). Một cửa sổ gồm
`context` bước đầu vào phía trước và `out_steps` bước có dự đoán; các bước dự đoán phải cùng một phần, và đầu vào
không được chạm phần có nhãn khác (vùng purge ≥ context + đợt dài nhất nên điều này luôn đúng).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

PURGE_CODE, TRAIN, VAL, ADAPT, TEST, ADAPT_VAL = 0, 1, 2, 3, 4, 5
PART = {"train": TRAIN, "val": VAL, "adapt": ADAPT, "test": TEST, "adapt_val": ADAPT_VAL}


def load_block(block: str) -> dict:
    d = C.CACHE_DIR / block
    out = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in
           ("x_net", "x_env", "parent", "y", "t_rem", "age", "censored", "interval")}
    out["meta"] = json.loads((d / "meta.json").read_text())
    return out


def split_codes(block: str, T: int) -> np.ndarray:
    """Mã phần cho từng bước. Vùng purge = LOOKBACK + MAX_EPISODE (168 bước) quanh mỗi ranh giới giữa hai phần có
    nhãn — cố định cho mọi mô hình để mọi mô hình dùng đúng một cách chia."""
    purge = C.PURGE
    code = np.full(T, TRAIN if block == "A" else TEST, np.int8)
    if block == "A":
        edges = np.linspace(0, T, C.N_SPLIT_BLOCKS + 1).astype(int)
        for b in C.VAL_BLOCKS:
            s, e = edges[b], edges[b + 1]
            code[s:e] = VAL
            code[max(0, s - purge):s] = PURGE_CODE
            code[e:min(T, e + purge)] = PURGE_CODE
    else:
        cut = int(T * C.B_ADAPT_FRAC)
        code[:cut] = ADAPT
        code[cut:cut + purge] = PURGE_CODE
    return code


class Normalizer:
    """log1p cho cột không âm có đuôi dài (max > 50), rồi z-score theo thống kê TRAIN; NaN → 0 sau chuẩn hoá."""

    def __init__(self, stats: dict):
        self.stats = stats

    @classmethod
    def fit(cls, x: np.ndarray, rows: np.ndarray, sample: int = 400_000, variant: str = "default") -> "Normalizer":
        """variant (phản biện m6): default = log1p cột đuôi dài + cắt ±10; nolog = bỏ log1p; noclip = bỏ cắt;
        nolog_noclip = bỏ cả hai. Biến thể ghi vào stats nên lúc dự đoán tự áp đúng."""
        rng = np.random.default_rng(C.SEED)
        idx = np.sort(rng.choice(rows, size=min(sample, len(rows)), replace=False))
        v = np.asarray(x[idx], dtype=np.float64).reshape(-1, x.shape[-1])
        log = (np.nanmin(v, 0) >= 0) & (np.nanmax(v, 0) > 50)
        if "nolog" in variant:
            log = np.zeros_like(log)
        v = np.where(log, np.log1p(np.clip(v, 0, None)), v)
        mu, sd = np.nanmean(v, 0), np.nanstd(v, 0)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-6), 1.0, sd)
        st = dict(log=log.tolist(), mean=np.nan_to_num(mu).tolist(), std=sd.tolist())
        if "noclip" in variant:
            st["clip"] = None
        return cls(st)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        log, mu, sd = (np.asarray(self.stats[k]) for k in ("log", "mean", "std"))
        x = np.where(log, np.log1p(np.clip(x, 0, None)), x)
        x = (x - mu) / sd
        clip = self.stats.get("clip", 10.0)
        if clip is not None:                                            # mặc định: y hệt bản cũ
            return np.clip(np.nan_to_num(x, nan=0.0), -clip, clip).astype(np.float32)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


ENV_PHYS = [C.ENV.index(c) for c in ("air_temperature", "air_humidity", "soil_temperature", "soil_humidity", "ph", "ec",
                                     "light", "missing_flag")]               # 7 biến vật lý + cờ thiếu của chúng
ENV_TIME = [C.ENV.index(c) for c in ("hour_sin", "hour_cos")]
STEPS_PER_DAY = 288


def env_view(x: np.ndarray, mode: str, block: str) -> np.ndarray:
    """Đối chứng đầu vào môi trường (đã chuẩn hoá, 0 = trung bình train):
      all       = nguyên bản
      time_only = chỉ giờ trong ngày (7 biến vật lý + cờ thiếu đặt về 0)
      phys_only = chỉ 7 biến vật lý + cờ thiếu (giờ trong ngày đặt về 0)
      shuffled  = 7 biến vật lý + cờ thiếu của mỗi nút bị dời vòng một số NGÀY nguyên ngẫu nhiên (30–120 ngày, cố định
                  theo khối, không theo seed huấn luyện): giữ phân bố và nhịp ngày đêm, phá khớp thời gian với mạng."""
    if mode == "all":
        return x
    x = np.array(x, dtype=np.float32, copy=True)
    if mode == "time_only":
        x[..., ENV_PHYS] = 0.0
    elif mode == "phys_only":
        x[..., ENV_TIME] = 0.0
    elif mode == "shuffled":
        rng = np.random.default_rng(1000 + "AB".index(block))
        days = rng.integers(30, 121, size=x.shape[1])
        for n, k in enumerate(days):
            x[:, n, ENV_PHYS] = np.roll(x[:, n, ENV_PHYS], int(k) * STEPS_PER_DAY, axis=0)
    else:
        raise ValueError(mode)
    return x


class WindowData:
    """Toàn bộ một khối trên thiết bị (GPU), cắt cửa sổ bằng chỉ số — 40 nút nhỏ nên không cần DataLoader."""

    def __init__(self, block: str, context: int, out_steps: int, device: str,
                 norm_net: Normalizer | None = None, norm_env: Normalizer | None = None, env_input: str = "all",
                 drop_channels: tuple = (), norm_variant: str = "default"):
        assert context <= C.LOOKBACK, f"đầu vào {context} bước vượt LOOKBACK {C.LOOKBACK}"
        raw = load_block(block)
        self.block, self.context, self.out_steps = block, context, out_steps
        self.T = raw["meta"]["T"]
        self.code = split_codes(block, self.T)
        if norm_net is None:                                    # chỉ fit trên khối A, bước train
            rows = np.flatnonzero(self.code == TRAIN)
            norm_net = Normalizer.fit(raw["x_net"], rows, variant=norm_variant)
            norm_env = Normalizer.fit(raw["x_env"], rows, variant=norm_variant)
        self.norm_net, self.norm_env = norm_net, norm_env
        t = lambda a, dt: torch.as_tensor(np.array(a), dtype=dt, device=device)      # chép khỏi mmap chỉ đọc
        self.x_net = t(norm_net(raw["x_net"]), torch.float32)          # (T, N, F)
        if drop_channels:                                               # phản biện M11: bỏ kênh = đặt về trung bình train
            cols = list(raw["meta"]["net_columns"])
            self.x_net[..., [cols.index(c) for c in drop_channels]] = 0.0
        self.x_env = t(env_view(norm_env(raw["x_env"]), env_input, block), torch.float32)   # (T, N, E)
        self.parent = t(raw["parent"], torch.long)                       # (T, N)
        self.y = t(raw["y"], torch.long)
        self.t_rem = t(raw["t_rem"], torch.long)
        self.censored = t(raw["censored"], torch.bool)
        self.age = np.asarray(raw["age"])                                 # chỉ baseline KM (CPU)
        self.meta = raw["meta"]

    # ------------------------------------------------------------------ chỉ số cửa sổ
    def window_starts(self, part: str) -> np.ndarray:
        """Bước đầu của PHẦN DỰ ĐOÁN (s) sao cho [s, s+out_steps) nằm trọn trong `part` và có đủ context (huấn luyện)."""
        ok = self.code == PART[part]
        L = self.out_steps
        run = np.convolve(ok.astype(np.int32), np.ones(L, np.int32), "valid") == L      # [s, s+L) đều thuộc part
        s = np.flatnonzero(run)
        return s[s >= self.context - 1]

    def runs(self, part: str) -> list[tuple[int, int]]:
        """Các dải liền [s, e) của `part` (đã bỏ context − 1 bước đầu khối) — đánh giá chạy nguyên dải một lượt,
        mô hình tích chập theo thời gian nên mọi bước của dải đều có dự đoán nhân quả."""
        ok = np.concatenate([[False], self.code == PART[part], [False]])
        d = np.diff(ok.astype(np.int8))
        out = []
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            s = max(s, self.context - 1)
            if e > s:
                out.append((int(s), int(e)))
        return out

    def batch(self, starts, length: int | None = None) -> dict:
        """Cửa sổ có phần dự đoán [s, s + length) cho mỗi s trong `starts` (length mặc định = out_steps)."""
        starts = torch.as_tensor(np.asarray(starts), device=self.x_net.device)
        c, L = self.context, length or self.out_steps
        inp = starts[:, None] - (c - 1) + torch.arange(c - 1 + L, device=starts.device)[None]   # (B, W)
        out = starts[:, None] + torch.arange(L, device=starts.device)[None]                     # (B, L)
        return dict(x_net=self.x_net[inp], x_env=self.x_env[inp], parent=self.parent[inp],
                    y=self.y[out], t_rem=self.t_rem[out], censored=self.censored[out], t_index=out)
