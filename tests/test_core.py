"""Kiểm các chỗ dễ sai: loss hazard, cây định tuyến, tính nhân quả, cổng môi trường, giải mã đợt, chia tập.

    python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.graph import routing_supports, static_adjacency
from decode.episodes import decode, match
from evaluation.metrics import KaplanMeierByCause
from models.ceres import CERES
from models.losses import bin_index, hazard_nll, median_remaining, survival_curve

VIEWS = {k: len(v) for k, v in C.VIEWS.items()}
SMALL = dict(blocks=2, layers=3, residual_channels=8, dilation_channels=8, skip_channels=16, end_channels=16, d_view=8)


def small_model(**kw) -> CERES:
    torch.manual_seed(0)
    return CERES(VIEWS, len(C.ENV), torch.as_tensor(static_adjacency()), cfg=SMALL, **kw).eval()


def random_inputs(W: int, B: int = 2):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(B, W, C.N_NODES, sum(VIEWS.values()), generator=g)
    e = torch.randn(B, W, C.N_NODES, len(C.ENV), generator=g)
    p = torch.randint(-1, C.N_NODES + 1, (B, W, C.N_NODES), generator=g)
    return x, e, p


# ------------------------------------------------------------------ loss hazard
def test_bin_index_edges():
    t = torch.tensor([1, 2, 3, 4, 5, 6, 7, 72, 73, 500])
    assert bin_index(t).tolist() == [0, 1, 2, 3, 4, 4, 5, 11, 12, 12]


def test_hazard_nll_by_hand():
    z = torch.zeros(1, C.N_BINS)                                   # h = 0,5 mọi bin
    # T_rem = 3 ⇒ bin 2: vượt bin 0, 1 rồi xảy ra ở bin 2 ⇒ −3 log 0,5
    assert hazard_nll(z, torch.tensor([3]), torch.tensor([False])).item() == pytest.approx(3 * np.log(2))
    # kiểm duyệt, biết T_rem ≥ 3 ⇒ chỉ vượt bin 0, 1 ⇒ −2 log 0,5
    assert hazard_nll(z, torch.tensor([3]), torch.tensor([True])).item() == pytest.approx(2 * np.log(2))


def test_survival_and_median():
    z = torch.full((1, C.N_BINS), -20.0)
    z[0, 4] = 20.0                                                 # chắc chắn kết thúc ở bin 4 = (4, 6]
    s = survival_curve(z)
    assert s[0, 3].item() == pytest.approx(1.0, abs=1e-6) and s[0, 4].item() == pytest.approx(0.0, abs=1e-6)
    assert median_remaining(s).item() == 6.0


def test_km_conditional():
    km = KaplanMeierByCause({c: np.array([10, 20]) for c in C.CAUSES})
    s = km(np.array([0]), np.array([15]))                          # chỉ còn đợt dài 20 ⇒ T_rem = 6
    edges = np.array(C.HAZARD_EDGES)
    assert np.allclose(s[0], (edges < 6).astype(float))


# ------------------------------------------------------------------ đồ thị
def test_static_adjacency_row_normalised():
    a = static_adjacency()
    assert a.shape == (C.N_NODES, C.N_NODES) and np.allclose(a.sum(1), 1) and (np.diag(a) > 0).all()


def test_routing_supports_entries():
    parent = torch.tensor([[[0, 1, 1, -1]]])                      # nút 2, 3 có cha là nút 1; nút 1 lên sink
    w = torch.tensor([[[0.9, 0.5, 0.3, 0.7]]])
    up, down = routing_supports(parent, w)
    # cha (chỉ số 0) nhận trung bình có trọng số từ con 1, 2: 0,5 / (0,8 + 1), 0,3 / 1,8
    assert up[0, 0, 1, 0].item() == pytest.approx(0.5 / 1.8) and up[0, 0, 2, 0].item() == pytest.approx(0.3 / 1.8)
    assert up[0, 0, 0].abs().sum() == 0 and up[0, 0, 3].abs().sum() == 0      # lên sink / không tuyến: không cạnh
    assert down[0, 0, 0, 1].item() == pytest.approx(0.5 / 1.5)


# ------------------------------------------------------------------ mô hình
def test_shapes_and_receptive_field():
    m = small_model()
    rf = m.receptive_field
    assert rf == 1 + 2 * 7
    x, e, p = random_inputs(rf + 9)
    out = m(x, e, p)
    assert out["state"].shape == (2, 10, C.N_NODES, C.N_CLASSES)
    assert out["hazard"].shape == (2, 10, C.N_NODES, len(C.CAUSES), C.N_BINS)
    assert out["view_weights"].shape == (2, 10, C.N_NODES, len(VIEWS))


def test_concat_fusion_ablation_runs():
    m = small_model(fusion="concat")
    x, e, p = random_inputs(m.receptive_field + 2)
    out = m(x, e, p)
    assert out["state"].shape == (2, 3, C.N_NODES, C.N_CLASSES)
    assert torch.allclose(out["view_weights"], torch.full_like(out["view_weights"], 1 / len(VIEWS)))


def test_causal_in_time():
    """Đổi đầu vào (mạng, môi trường, cây định tuyến) từ bước τ trở đi không được đổi đầu ra trước τ."""
    m = small_model()
    with torch.no_grad():
        m.a_env.fill_(0.5)                                         # mở cổng môi trường để kiểm cả nhánh đó
    W = m.receptive_field + 20
    x, e, p = random_inputs(W)
    base = m(x, e, p)["state"]
    tau = W - 8
    x2, e2, p2 = x.clone(), e.clone(), p.clone()
    x2[:, tau:] += 5
    e2[:, tau:] -= 3
    p2[:, tau:] = 0
    new = m(x2, e2, p2)["state"]
    first_out = W - base.shape[1]                                  # chỉ số bước của đầu ra đầu tiên
    k = tau - first_out
    assert torch.allclose(base[:, :k], new[:, :k], atol=1e-5)
    assert not torch.allclose(base[:, k:], new[:, k:])


def test_env_gate_closed_at_init():
    """a_env = 0 ⇒ môi trường đóng góp đúng 0: đổi đầu vào môi trường không đổi đầu ra."""
    m = small_model()
    x, e, p = random_inputs(m.receptive_field + 4)
    assert torch.equal(m(x, e, p)["state"], m(x, torch.randn_like(e), p)["state"])


# ------------------------------------------------------------------ giải mã đợt
def test_decode_merge_drop_and_match():
    pred = np.zeros((30, C.N_NODES), np.int64)
    pred[5:10, 0] = 1
    pred[11:15, 0] = 1                                             # khe 1 bước ⇒ nối thành [5, 14]
    pred[20:22, 0] = 1                                             # 2 bước < 3 ⇒ bỏ
    eps = decode(pred)
    assert eps[["node_id", "cause", "t0", "t1"]].values.tolist() == [[1, "congestion_burst", 5, 14]]
    gt = pd.DataFrame([[1, "congestion_burst", 6, 15], [2, "interference", 0, 5]],
                      columns=["node_id", "cause", "t0", "t1"])
    r = match(eps, gt)
    assert r["per_cause"]["congestion_burst"]["f1"] == 1.0 and r["per_cause"]["interference"]["recall"] == 0.0


# ------------------------------------------------------------------ dữ liệu (cần cache/A)
@pytest.mark.skipif(not (C.CACHE_DIR / "A" / "y.npy").exists(), reason="chưa chạy data/build_arrays.py")
def test_labels_and_split():
    from data.dataset import PURGE_CODE, TRAIN, VAL, split_codes
    y = np.load(C.CACHE_DIR / "A" / "y.npy", mmap_mode="r")
    t_rem = np.load(C.CACHE_DIR / "A" / "t_rem.npy", mmap_mode="r")
    assert ((np.asarray(t_rem) > 0) == (np.asarray(y) > 0)).all()             # có thời gian còn lại ⇔ bất thường
    code = split_codes("A", y.shape[0])
    # mọi bước train cách mọi bước val ít nhất LOOKBACK + đợt dài nhất
    tr, va = np.flatnonzero(code == TRAIN), np.flatnonzero(code == VAL)
    i = np.clip(np.searchsorted(tr, va), 1, len(tr) - 1)
    gap = np.minimum(np.abs(tr[i] - va), np.abs(tr[i - 1] - va)).min()
    assert gap > C.PURGE and (code == PURGE_CODE).any()


# ------------------------------------------------------------------ baseline dự đoán dày
@pytest.mark.parametrize("name", ["gwnet", "mtgnn", "stgcn", "mstcn"])
def test_dense_baselines_causal(name):
    """Bản chuyển sang dự đoán dày theo bước của từng baseline vẫn nhân quả và đúng hình dạng."""
    from models.factory import build
    torch.manual_seed(0)
    m = build(name, VIEWS, {}, {}, {}).eval()
    W = m.receptive_field + 12
    x, e, p = random_inputs(W, B=1)
    torch.manual_seed(1)                                           # MTGNN gốc cộng nhiễu ngẫu nhiên khi chọn top-k
    out = m(x, e, p)["state"]
    assert out.shape == (1, 13, C.N_NODES, C.N_CLASSES)
    tau = W - 5
    x2, e2 = x.clone(), e.clone()
    x2[:, tau:] += 3
    e2[:, tau:] -= 3
    torch.manual_seed(1)
    new = m(x2, e2, p)["state"]
    k = tau - (W - out.shape[1])
    assert torch.allclose(out[:, :k], new[:, :k], atol=1e-5) and not torch.allclose(out[:, k:], new[:, k:])


def test_softnms_python_matches_reference_order():
    from baselines.actionformer_lib.utils.nms_1d_cpu import nms, softnms
    segs = torch.tensor([[0., 10.], [1., 11.], [20., 30.], [0., 9.]])
    scores = torch.tensor([0.9, 0.8, 0.7, 0.95])
    keep = nms(segs, scores, 0.5)
    assert keep.tolist() == [3, 2]                                 # 0, 1 trùng mạnh với 3
    dets = torch.empty(4, 3)
    inds = softnms(segs, scores, dets, 0.1, 0.5, 0.001, 2)
    assert inds[0].item() == 3 and dets[0, 2].item() == pytest.approx(0.95)
