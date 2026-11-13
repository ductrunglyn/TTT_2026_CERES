"""Baseline đơn nhiệm (đầu ra 3): DeepHit một rủi ro (Lee et al., AAAI 2018) theo bản `DeepHitSingle` của pycox
(github.com/havakv/pycox commit 3eccdd7, BSD-2): PMF trên K bin + một cột "sau lưới", loss = α·NLL_PMF + (1 − α)·rank
(α = 0,2, σ = 0,1 — mặc định pycox). Đầu vào: 348 đặc trưng cửa sổ + one-hot nguyên nhân THẬT (như Kaplan–Meier).
MLP 2 lớp ẩn 256 (BatchNorm, ReLU, dropout 0,1). Học trên nút–bước bất thường thật của train; chọn epoch theo loss val.

    python baselines/deephit.py --name base_deephit
    python baselines/deephit.py --name base_deephit --predict-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.features import FeatureMaker
from configs import config as C
from data.dataset import Normalizer, WindowData
from models.losses import bin_index

ALPHA, SIGMA = 0.2, 0.1


def pad_col(x):
    return torch.cat([x, torch.zeros_like(x[:, :1])], 1)


def nll_pmf(phi, idx, events, eps=1e-7):
    """pycox.models.loss.nll_pmf."""
    events = events.float().view(-1)
    idx = idx.view(-1, 1)
    phi = pad_col(phi)
    gamma = phi.max(1)[0]
    cumsum = phi.sub(gamma.view(-1, 1)).exp().cumsum(1)
    sum_ = cumsum[:, -1]
    part1 = phi.gather(1, idx).view(-1).sub(gamma).mul(events)
    part2 = -sum_.relu().add(eps).log()
    part3 = sum_.sub(cumsum.gather(1, idx).view(-1)).relu().add(eps).log().mul(1. - events)
    return -(part1 + part2 + part3).mean()


def rank_loss(phi, idx, events):
    """pycox rank_loss_deephit_single với pair_rank_mat trong batch."""
    pmf = torch.softmax(pad_col(phi), 1)
    y = torch.zeros_like(pmf).scatter(1, idx.view(-1, 1), 1.0)
    d, e = idx.view(-1, 1).float(), events.view(-1, 1).float()
    rank_mat = ((d < d.T) & (e > 0)) | ((d == d.T) & (e > 0) & (e.T == 0))
    r = pmf.cumsum(1) @ y.T
    r = (r.diag().view(1, -1) - r).T                              # R_ij = F_i(T_i) − F_j(T_i)
    return (rank_mat.float() * torch.exp(-r / SIGMA)).mean(1).mean()


def targets(t_rem: np.ndarray, censored: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Chỉ số bin (sự kiện) hoặc bin(c) − 1 (kiểm duyệt: biết T_rem ≥ c ⇒ bin > bin(c) − 1); bỏ mẫu không mang tin."""
    k = bin_index(torch.as_tensor(t_rem.astype(np.int64))).numpy()
    idx = np.where(censored, k - 1, k)
    ok = idx >= 0
    return torch.as_tensor(idx[ok]), torch.as_tensor(~censored[ok]), ok


class Net(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, C.N_BINS))

    def forward(self, x):
        return self.mlp(x)


def rows(data, part):
    """Nút–bước bất thường thật trong `part`: (t, n, đặc trưng cần) — dùng nguyên nhân thật như KM."""
    steps = np.concatenate([np.arange(s, e) for s, e in data.runs(part)])
    y = data.y.numpy()[steps]
    ti, ni = np.nonzero(y > 0)
    t = steps[ti]
    return t, ni, data.y.numpy()[t, ni] - 1, data.t_rem.numpy()[t, ni], data.censored.numpy()[t, ni]


def make_x(fm, t, n, cause):
    return np.concatenate([fm(t, n), np.eye(len(C.CAUSES), dtype=np.float32)[cause]], 1)


@torch.no_grad()
def survival(net, X, dev) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), 65536):
        phi = net(torch.as_tensor(X[i:i + 65536], device=dev))
        pmf = torch.softmax(pad_col(phi.float()), 1)
        out.append((1 - pmf.cumsum(1))[:, :len(C.HAZARD_EDGES)].cpu().numpy())   # S_k = P(T_rem > edge_k)
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_deephit")
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(C.SEED)

    if args.predict_test:
        cfg = json.loads((out / "config.json").read_text())
        data = WindowData("B", C.LOOKBACK, 1, "cpu", Normalizer(cfg["norm_net"]), Normalizer(cfg["norm_env"]))
        fm = FeatureMaker(data)
        net = Net(fm.n_feat + len(C.CAUSES)).to(dev)
        net.load_state_dict(torch.load(out / "model.pt"))
        t, n, c, _, _ = rows(data, "test")
        np.savez(out / "pred_test.npz", t=t, n=n, surv=survival(net, make_x(fm, t, n, c), dev).astype(np.float16))
        return

    data = WindowData("A", C.LOOKBACK, 1, "cpu")
    fm = FeatureMaker(data)
    t, n, c, tr_, ce = rows(data, "train")
    X = make_x(fm, t, n, c)
    idx, ev, ok = targets(tr_, ce)
    X = torch.as_tensor(X[ok], device=dev)
    idx, ev = idx.to(dev), ev.to(dev)
    tv, nv, cv, trv, cev = rows(data, "val")
    Xv_np = make_x(fm, tv, nv, cv)
    idv, evv, okv = targets(trv, cev)
    Xv = torch.as_tensor(Xv_np[okv], device=dev)
    idv, evv = idv.to(dev), evv.to(dev)

    net = Net(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=C.TRAIN["lr"], weight_decay=C.TRAIN["weight_decay"])
    rng = np.random.default_rng(C.SEED)
    best, bad, hist = np.inf, 0, []
    for ep in range(C.TRAIN["epochs"]):
        net.train()
        tic = time.time()
        perm = torch.as_tensor(rng.permutation(len(X)), device=dev)
        for i in range(0, len(X), 1024):
            j = perm[i:i + 1024]
            phi = net(X[j])
            loss = ALPHA * nll_pmf(phi, idx[j], ev[j]) + (1 - ALPHA) * rank_loss(phi, idx[j], ev[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = []
            for i in range(0, len(Xv), 1024):
                phi = net(Xv[i:i + 1024])
                vl.append(float(ALPHA * nll_pmf(phi, idv[i:i + 1024], evv[i:i + 1024])
                                + (1 - ALPHA) * rank_loss(phi, idv[i:i + 1024], evv[i:i + 1024])))
        hist.append(dict(epoch=ep, val_loss=float(np.mean(vl)), sec=time.time() - tic))
        print(json.dumps(hist[-1]), flush=True)
        if hist[-1]["val_loss"] < best:
            best, bad = hist[-1]["val_loss"], 0
            torch.save(net.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= C.TRAIN["patience"]:
                break
    net.load_state_dict(torch.load(out / "model.pt"))
    np.savez(out / "pred_val.npz", t=tv, n=nv, surv=survival(net, Xv_np, dev).astype(np.float16))
    (out / "config.json").write_text(json.dumps(dict(model="deephit", alpha=ALPHA, sigma=SIGMA, n_train=len(X),
                                                     norm_net=data.norm_net.stats, norm_env=data.norm_env.stats),
                                                indent=1))
    (out / "best.json").write_text(json.dumps(min(hist, key=lambda r: r["val_loss"])))
    print(f"[{args.name}] xong — epoch tốt nhất {min(hist, key=lambda r: r['val_loss'])['epoch']}")


if __name__ == "__main__":
    main()
