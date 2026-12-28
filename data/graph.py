"""Đồ thị tĩnh theo khoảng cách (node_metadata) và cây định tuyến động theo bước (parent_id)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

PARENT_RADIUS_M = 25.0                     # giới hạn ứng viên nút cha của bộ mô phỏng (bài DIB §4.3.3)


def distance_kernel(block: str = "A") -> np.ndarray:
    """Nhân Gauss exp(−d²/σ²) cho cặp cách nhau ≤ 25 m (σ = độ lệch chuẩn các khoảng cách đó), có tự nối."""
    meta = pd.read_csv(C.node_metadata_path(block))
    meta = meta[meta.node_id.between(1, C.N_NODES)].sort_values("node_id")
    xy = meta[["x_m", "y_m"]].to_numpy()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    near = d <= PARENT_RADIUS_M
    sigma = d[near & (d > 0)].std()
    return np.where(near, np.exp(-(d / sigma) ** 2), 0.0)


def static_adjacency(block: str = "A") -> np.ndarray:
    """Nhân khoảng cách chuẩn hoá hàng D⁻¹A như `asym_adj` của Graph WaveNet."""
    a = distance_kernel(block)
    return (a / a.sum(1, keepdims=True)).astype(np.float32)


def scaled_laplacian(block: str = "A") -> np.ndarray:
    """L̃ = 2L/λ_max − I với L = I − D^(−1/2) A D^(−1/2) (A không tự nối) — cho tích chập Chebyshev của STGCN."""
    a = distance_kernel(block)
    np.fill_diagonal(a, 0.0)
    deg = a.sum(1)
    inv = np.where(deg > 0, deg ** -0.5, 0.0)
    lap = np.eye(len(a)) - inv[:, None] * a * inv[None]
    lam = np.linalg.eigvalsh(lap).max()
    return (2 * lap / lam - np.eye(len(a))).astype(np.float32)


def static_parent(block: str = "A") -> np.ndarray:
    """Cây tĩnh cho đối chứng TN2: nút cha thường gặp nhất của mỗi nút trên các bước TRAIN của khối A
    (0 = sink; bỏ qua bước không có tuyến). Trả (N,) theo quy ước của `parent`.
    block="B": dùng phần ADAPT (20 % đầu khối B, trước test) — cho khối B có topo khác A (xem predict.py)."""
    from data.dataset import ADAPT, TRAIN, split_codes
    par = np.load(C.CACHE_DIR / block / "parent.npy")
    par = par[split_codes(block, len(par)) == (TRAIN if block == "A" else ADAPT)]
    out = np.empty(par.shape[1], np.int64)
    for n in range(par.shape[1]):
        v = par[:, n][par[:, n] >= 0]
        out[n] = np.bincount(v.astype(np.int64)).argmax() if len(v) else -1
    return out


def undirected_supports(parent: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Đối chứng TN2 (cây động vô hướng): cùng cạnh cha–con và trọng số với `routing_supports` nhưng đối xứng,
    chuẩn hoá theo cùng cách (chia cho tổng trọng số vào + 1). Trả một ma trận (B, T, N, N) dùng cho cả hai ô."""
    B, T, N = parent.shape
    col = torch.where(parent >= 1, parent - 1, torch.full_like(parent, N))
    a = torch.zeros(B, T, N, N + 1, device=parent.device, dtype=weight.dtype)
    a.scatter_(-1, col.unsqueeze(-1), weight.unsqueeze(-1))
    a = a[..., :N]
    sym = a + a.transpose(-1, -2)
    return sym / (sym.sum(-2, keepdim=True) + 1.0)


def undirected_supports2(parent: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Đối chứng vô hướng có HAI kênh độc lập (nhận xét 6c): cùng cây đối xứng, cùng trọng số cạnh, hai phép chuẩn
    hoá khác nhau — chia theo tổng trọng số của nút NHẬN (như `undirected_supports`) và theo tổng trọng số của nút
    GỬI. Hai ma trận khác nhau (khi bậc các nút khác nhau) nhưng không mang thông tin về hướng con → cha."""
    B, T, N = parent.shape
    col = torch.where(parent >= 1, parent - 1, torch.full_like(parent, N))
    a = torch.zeros(B, T, N, N + 1, device=parent.device, dtype=weight.dtype)
    a.scatter_(-1, col.unsqueeze(-1), weight.unsqueeze(-1))
    a = a[..., :N]
    sym = a + a.transpose(-1, -2)
    return sym / (sym.sum(-2, keepdim=True) + 1.0), sym / (sym.sum(-1, keepdim=True) + 1.0)


def routing_supports(parent: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cây định tuyến tại mỗi bước → hai ma trận truyền (B, T, N, N) theo quy ước `nconv` của GWNet
    (x'_w = Σ_v x_v A[v, w]):
        up   — con → cha  (A[con, cha] = trọng số cạnh)
        down — cha → con
    parent: (B, T, N) — −1 không tuyến, 0 sink, 1..N node_id của cha. weight: (B, T, N) ∈ (0, 1), trọng số cạnh
    lên cha của từng nút (học từ view liên kết). Nút đích nhận trung bình có trọng số: chia cho (tổng trọng số vào + 1)
    để nút không có cạnh vào giữ nguyên 0 và trọng số cạnh vẫn có tác dụng khi chỉ có một cạnh."""
    B, T, N = parent.shape
    col = torch.where(parent >= 1, parent - 1, torch.full_like(parent, N))        # sink / không tuyến → cột giả N
    a = torch.zeros(B, T, N, N + 1, device=parent.device, dtype=weight.dtype)
    a.scatter_(-1, col.unsqueeze(-1), weight.unsqueeze(-1))
    a = a[..., :N]
    up = a / (a.sum(-2, keepdim=True) + 1.0)
    at = a.transpose(-1, -2)
    down = at / (at.sum(-2, keepdim=True) + 1.0)
    return up, down
