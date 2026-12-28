"""Dựng mô hình dự đoán dày theo bước từ tên + cấu hình đã lưu (config.json của mỗi lượt chạy)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.graph import scaled_laplacian, static_adjacency

DENSE_MODELS = ("ceres", "gwnet", "mtgnn", "stgcn", "mstcn", "dcrnn", "lakha", "hifinet")


def build(name: str, view_sizes: dict, flags: dict, model_cfg: dict, train_cfg: dict) -> torch.nn.Module:
    in_dim = sum(view_sizes.values()) + len(C.ENV)
    if name == "ceres":
        from models.ceres import CERES
        static = None if flags.get("no_static") else torch.as_tensor(static_adjacency())
        m = CERES(view_sizes, len(C.ENV), static, use_env=not flags.get("no_env"),
                  use_routing=not flags.get("no_routing"), use_adaptive=not flags.get("no_adaptive"),
                  fusion=flags.get("fusion", "attention"), cfg=model_cfg,
                  routing_mode=flags.get("routing_mode", "dynamic"), env_mode=flags.get("env_mode", "film_gate"),
                  skip_mode=flags.get("skip_mode", "gwnet"))
    elif name == "gwnet":
        from models.baselines.gwnet import GWNet
        m = GWNet(in_dim, torch.as_tensor(static_adjacency()), model_cfg)
    elif name == "mtgnn":
        from models.baselines.mtgnn import MTGNN
        m = MTGNN(in_dim, C.N_NODES)
    elif name == "stgcn":
        from models.baselines.stgcn import STGCN
        m = STGCN(in_dim, torch.as_tensor(scaled_laplacian()))
    elif name == "dcrnn":                                     # phản biện M15(ii): đồ thị có hướng cố định (cây tĩnh)
        from data.graph import static_parent
        from models.baselines.dcrnn import DCRNN
        m = DCRNN(in_dim, static_parent())
    elif name == "lakha":                                     # phản biện M15(iii): STGNN của Lakha, có giám sát
        from models.baselines.lakha import LakhaSTGNN
        m = LakhaSTGNN(in_dim, h_window=int(model_cfg.get("lakha_h", 24)))
    elif name == "hifinet":                                   # phản biện M15(iii): HiFiNet, có giám sát
        from models.baselines.hifinet import HiFiNet
        m = HiFiNet(in_dim, w=int(model_cfg.get("hifinet_w", 94)))
    elif name == "mstcn":
        from models.baselines.mstcn import MSTCN
        m = MSTCN(in_dim)
    else:
        raise ValueError(name)
    m.input_noise, m.feat_drop = train_cfg.get("input_noise", 0.0), train_cfg.get("feat_drop", 0.0)
    assert m.receptive_field <= C.LOOKBACK, f"{name}: trường nhìn {m.receptive_field} > LOOKBACK"
    return m
