"""Baseline đơn nhiệm (đầu ra 1; đầu ra 2 qua cùng bộ giải mã): HistGradientBoosting 6 lớp trên 348 đặc trưng cửa sổ.

Huấn luyện trên 800.000 nút–bước rút ngẫu nhiên từ train (seed 42), trọng số mẫu = trọng số lớp của CERES. Số vòng
chọn trên val bằng warm start ∈ {10, 20, 30, 50, 100, 200} theo log-loss có trọng số lớp (cùng tiêu chí CE của các mô hình
học sâu). Ghi pred_val.npz; `--predict-test` ghi pred_test.npz (chỉ gọi ở bước chấm test cuối).

    python baselines/hgb.py --name base_hgb
    python baselines/hgb.py --name base_hgb --predict-test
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
from configs import config as C
from data.dataset import TRAIN, Normalizer, WindowData
from models.losses import class_weights

N_TRAIN = 800_000
ITERS = (10, 20, 30, 50, 100, 200)   # val tệ dần từ 50 → 100 → 200 → 400 ⇒ lưới mở xuống dưới


def predict_part(clf, data, fm: FeatureMaker, part: str) -> dict:
    spans = data.runs(part)
    steps = np.concatenate([np.arange(s, e) for s, e in spans])
    probs = []
    for i in range(0, len(steps), 4096):
        st = steps[i:i + 4096]
        probs.append(clf.predict_proba(fm.grid(st)).reshape(len(st), C.N_NODES, C.N_CLASSES).astype(np.float32))
    return dict(spans=spans, t=steps, prob=np.concatenate(probs))


def save_pred(path: Path, pred: dict) -> None:
    np.savez(path, t=pred["t"], prob=pred["prob"].astype(np.float16), spans=np.asarray(pred["spans"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_hgb")
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)

    if args.predict_test:
        cfg = json.loads((out / "config.json").read_text())
        clf = pickle.loads((out / "model.pkl").read_bytes())
        dataB = WindowData("B", C.LOOKBACK, 1, "cpu", Normalizer(cfg["norm_net"]), Normalizer(cfg["norm_env"]))
        save_pred(out / "pred_test.npz", predict_part(clf, dataB, FeatureMaker(dataB), "test"))
        return

    data = WindowData("A", C.LOOKBACK, 1, "cpu")
    fm = FeatureMaker(data)
    y_all = data.y.numpy()
    rng = np.random.default_rng(C.SEED)
    tr_steps = data.window_starts("train")
    t = rng.choice(tr_steps, N_TRAIN)
    n = rng.integers(0, C.N_NODES, N_TRAIN)
    keep = y_all[t, n] != C.IGNORE
    t, n = t[keep], n[keep]
    X, y = fm(t, n), y_all[t, n]
    cw = class_weights(y_all[data.code == TRAIN]).numpy()
    va_steps = np.concatenate([np.arange(s, e) for s, e in data.runs("val")])
    Xv, yv = fm.grid(va_steps), y_all[va_steps].reshape(-1)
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
    (out / "config.json").write_text(json.dumps(dict(model="hgb", n_train=int(len(y)), iters=ITERS, chosen=best[1],
                                                     norm_net=data.norm_net.stats, norm_env=data.norm_env.stats,
                                                     history=hist), indent=1))
    save_pred(out / "pred_val.npz", predict_part(clf, data, fm, "val"))
    (out / "best.json").write_text(json.dumps(dict(max_iter=best[1], val_loss=best[0])))
    print(f"[{args.name}] chọn max_iter={best[1]} (log-loss val {best[0]:.4f})")


if __name__ == "__main__":
    main()
