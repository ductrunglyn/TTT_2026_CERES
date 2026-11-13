"""Dựng mô hình dự đoán dày theo bước từ tên + cấu hình đã lưu (config.json của mỗi lượt chạy)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.graph import scaled_laplacian, static_adjacency

DENSE_MODELS = ("ceres", "gwnet", "mtgnn", "stgcn", "mstcn")


def build(name: str, view_sizes: dict, flags: dict, model_cfg: dict, train_cfg: dict) -> torch.nn.Module:
    in_dim = sum(view_sizes.values()) + len(C.ENV)
    if name == "ceres":
        from models.ceres import CERES
        static = None if flags.get("no_static") else torch.as_tensor(static_adjacency())
        m = CERES(view_sizes, len(C.ENV), static, use_env=not flags.get("no_env"),
                  use_routing=not flags.get("no_routing"), use_adaptive=not flags.get("no_adaptive"),
                  fusion=flags.get("fusion", "attention"), cfg=model_cfg,
                  routing_mode=flags.get("routing_mode", "dynamic"))
    elif name == "gwnet":
        from models.baselines.gwnet import GWNet
        m = GWNet(in_dim, torch.as_tensor(static_adjacency()), model_cfg)
    elif name == "mtgnn":
        from models.baselines.mtgnn import MTGNN
        m = MTGNN(in_dim, C.N_NODES)
    elif name == "stgcn":
        from models.baselines.stgcn import STGCN
        m = STGCN(in_dim, torch.as_tensor(scaled_laplacian()))
    elif name == "mstcn":
        from models.baselines.mstcn import MSTCN
        m = MSTCN(in_dim)
    else:
        raise ValueError(name)
    m.input_noise, m.feat_drop = train_cfg.get("input_noise", 0.0), train_cfg.get("feat_drop", 0.0)
    assert m.receptive_field <= C.LOOKBACK, f"{name}: trường nhìn {m.receptive_field} > LOOKBACK"
    return m
