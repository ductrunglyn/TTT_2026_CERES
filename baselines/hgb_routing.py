"""Baseline phản biện M15(i): gradient boosting NHẬN BIẾT ĐỊNH TUYẾN, không mạng đồ thị — câu hỏi "có cần GNN không".

Đặc trưng của nút n tại bước t = 348 đặc trưng cửa sổ của chính nút (baselines/features.py)
  + nút cha HIỆN TẠI π_t(n): 48 kênh mạng tại t và trung bình 12 bước (96), cờ "cha là sink", cờ "không có tuyến";
  + các nút con hiện tại (π_t(j) = n): số con, trung bình 48 kênh mạng của chúng tại t (49).
⇒ 495 đặc trưng, chỉ dùng quá khứ. Học như baselines/hgb.py: HistGradientBoosting 6 lớp, ≈ 800.000 nút–bước train
(20.000 bước ngẫu nhiên × 40 nút), trọng số lớp của CERES, số vòng chọn trên val theo log-loss có trọng số.

    python baselines/hgb_routing.py --name base_hgb_routing            # học + pred_val
    python baselines/hgb_routing.py --name base_hgb_routing --predict-test
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import HistGradientBoostingClassifier

from baselines.features import FeatureMaker
from baselines.hgb import ITERS
from configs import config as C
from data.dataset import TRAIN, Normalizer, WindowData
from models.losses import class_weights

N_STEPS = 20_000
NNET = 48


class RoutingFeatures:
    def __init__(self, data):
        self.fm = FeatureMaker(data)
        self.x = data.x_net.cpu().numpy().astype(np.float32)               # (T, N, 48)
        cs = np.concatenate([np.zeros((1,) + self.x.shape[1:]), np.cumsum(self.x, 0, dtype=np.float64)])
        self.m12 = ((cs[12:] - cs[:-12]) / 12).astype(np.float32)          # m12[t − 11] = trung bình [t − 11, t]
        self.par = data.parent.cpu().numpy()
        self.n_feat = self.fm.n_feat + 2 * NNET + 2 + 1 + NNET

    def grid(self, steps: np.ndarray) -> np.ndarray:
        N = C.N_NODES
        own = self.fm.grid(steps).reshape(len(steps), N, -1)
        p = self.par[steps]                                                  # (k, N)
        has = p >= 1
        pi = np.where(has, p - 1, 0)
        xc = self.x[steps]                                                   # (k, N, 48)
        mm = self.m12[steps - 11]
        kk = np.arange(len(steps))[:, None]
        par_cur = np.where(has[..., None], xc[kk, pi], 0.0)
        par_m12 = np.where(has[..., None], mm[kk, pi], 0.0)
        flags = np.stack([(p == 0), (p < 0)], -1).astype(np.float32)
        onehot = np.zeros((len(steps), N, N), np.float32)                   # [k, con, cha]
        kc, cc = np.nonzero(has)
        onehot[kc, cc, pi[kc, cc]] = 1.0
        cnt = onehot.sum(1)                                                  # (k, N) số con
        ch_mean = np.einsum("kcp,kcf->kpf", onehot, xc) / np.maximum(cnt, 1)[..., None]
        out = np.concatenate([own, par_cur, par_m12, flags, cnt[..., None], ch_mean], -1)
        return out.reshape(len(steps) * N, -1).astype(np.float32)


def predict_part(clf, data, rf: RoutingFeatures, part: str) -> dict:
    spans = data.runs(part)
    steps = np.concatenate([np.arange(s, e) for s, e in spans])
    probs = []
    for i in range(0, len(steps), 2048):
        st = steps[i:i + 2048]
        probs.append(clf.predict_proba(rf.grid(st)).reshape(len(st), C.N_NODES, C.N_CLASSES).astype(np.float32))
    return dict(spans=spans, t=steps, prob=np.concatenate(probs))


def save_pred(path: Path, pred: dict) -> None:
    np.savez(path, t=pred["t"], prob=pred["prob"].astype(np.float16), spans=np.asarray(pred["spans"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_hgb_routing")
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.predict_test:
        cfg = json.loads((out / "config.json").read_text())
        clf = pickle.loads((out / "model.pkl").read_bytes())
        dataB = WindowData("B", C.LOOKBACK, 1, "cpu", Normalizer(cfg["norm_net"]), Normalizer(cfg["norm_env"]))
        save_pred(out / "pred_test.npz", predict_part(clf, dataB, RoutingFeatures(dataB), "test"))
        return
    data = WindowData("A", C.LOOKBACK, 1, "cpu")
    rf = RoutingFeatures(data)
    y_all = data.y.numpy()
    rng = np.random.default_rng(C.SEED)
    st = np.sort(rng.choice(data.window_starts("train"), N_STEPS, replace=False))
    X = np.concatenate([rf.grid(st[i:i + 2048]) for i in range(0, len(st), 2048)])
    y = y_all[st].reshape(-1)
    keep = y != C.IGNORE
    X, y = X[keep], y[keep]
    cw = class_weights(y_all[data.code == TRAIN]).numpy()
    va = np.concatenate([np.arange(s, e) for s, e in data.runs("val")])
    Xv = np.concatenate([rf.grid(va[i:i + 2048]) for i in range(0, len(va), 2048)])
    yv = y_all[va].reshape(-1)
    mv = yv != C.IGNORE
    clf = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, early_stopping=False,
                                         random_state=C.SEED, warm_start=True)
    best, hist = (np.inf, None, None), []
    for it in ITERS:
        tic = time.time()
        clf.set_params(max_iter=it)
        clf.fit(X, y, sample_weight=cw[y])
        p = clf.predict_proba(Xv[mv])
        ll = float(np.sum(cw[yv[mv]] * -np.log(np.clip(p[np.arange(len(p)), yv[mv]], 1e-12, 1))) / cw[yv[mv]].sum())
        hist.append(dict(max_iter=it, val_loss=ll, sec=time.time() - tic))
        print(json.dumps(hist[-1]), flush=True)
        if ll < best[0]:
            best = (ll, it, pickle.dumps(clf))
    clf = pickle.loads(best[2])
    (out / "model.pkl").write_bytes(best[2])
    (out / "config.json").write_text(json.dumps(dict(model="hgb_routing", n_train=int(len(y)), n_feat=int(X.shape[1]),
                                                     iters=ITERS, chosen=best[1], norm_net=data.norm_net.stats,
                                                     norm_env=data.norm_env.stats, history=hist), indent=1))
    save_pred(out / "pred_val.npz", predict_part(clf, data, rf, "val"))
    (out / "best.json").write_text(json.dumps(dict(max_iter=best[1], val_loss=best[0])))
    print(f"[{args.name}] chọn max_iter={best[1]} (log-loss val {best[0]:.4f})")


if __name__ == "__main__":
    main()
