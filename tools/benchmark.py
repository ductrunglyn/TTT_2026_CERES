"""Đo hiệu năng mọi mô hình theo cùng một cách, mỗi lần một mô hình trên GPU (RTX 5090; không chạy việc khác):
  n_params        số tham số học được
  train_epoch_s   một epoch huấn luyện (đúng số bước lặp, batch, AMP như script huấn luyện của mô hình đó)
  val_epoch_s     một lượt val chạy sau mỗi epoch để chọn epoch / dừng sớm
  once_s          việc làm một lần trước khi huấn luyện (trích đặc trưng thủ công của HGB, DeepHit)
  epochs_run      số epoch lượt thật đã chạy (gồm cả các epoch sau epoch tốt nhất, tới khi dừng sớm)
  train_total_min = (once_s + epochs_run · (train_epoch_s + val_epoch_s)) / 60
  test_s          suy luận toàn bộ test (79.436 bước × 40 nút) theo đúng cách predict, không tính đọc/ghi đĩa
  online_ms       độ trễ khi có MỘT bước mới: dự đoán cho cả 40 nút từ cửa sổ gần nhất (batch 1)
Ghi results/<tên>/efficiency.json. Lượt hậu tố _r1 của baseline có cùng kiến trúc với lượt gốc ⇒ dùng lại số đo
theo epoch, chỉ thay epochs_run.

    python tools/benchmark.py reg_r1_wd base_gwnet base_hgb ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.dataset import Normalizer, WindowData
from evaluation.runner import predict_part, quick_scores
from models.losses import ceres_loss
from predict import load_model

DEV = "cuda"
R = C.RESULTS_DIR
IN_DIM = sum(len(v) for v in C.VIEWS.values()) + len(C.ENV)
ARGS = argparse.Namespace(iters=50, warm=5, reps=100)


def clock(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


def per_iter(step) -> float:
    for _ in range(ARGS.warm):
        step()
    return clock(lambda: [step() for _ in range(ARGS.iters)])[1] / ARGS.iters


@torch.no_grad()
def online_ms(fn) -> float:
    for _ in range(10):
        fn()
    return clock(lambda: [fn() for _ in range(ARGS.reps)])[1] / ARGS.reps * 1000


def epochs_from_log(name: str) -> int:
    return sum(line.startswith('{"epoch"') for line in (R / name / "train.log").read_text().splitlines())


def norms(cfg: dict) -> dict:
    return dict(norm_net=Normalizer(cfg["norm_net"]), norm_env=Normalizer(cfg["norm_env"]))


def t_online(data) -> int:
    return data.runs("test")[0][0] + 1000


# ------------------------------------------------------------------ mô hình học sâu dạng dày / dạng cửa sổ
def bench_deep(name: str) -> dict:
    model, cfg = load_model(name, DEV)
    T, cls_w = cfg["train_cfg"], torch.as_tensor(cfg["class_weights"], device=DEV)
    ls, lst = cfg["lambda_surv"], cfg["lambda_state"]
    window = cfg["model"] in ("timesnet", "itransformer")
    rf = model.receptive_field
    dA = WindowData("A", rf, 1 if window else C.OUT_STEPS, DEV, **norms(cfg))
    dB = WindowData("B", rf, 1 if window else C.OUT_STEPS, DEV, **norms(cfg))
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    starts, rng = dA.window_starts("train"), np.random.default_rng(0)
    if window:
        from train_window import POS_PER_BATCH, forward_windows, predict_windows
        fwd = lambda b: forward_windows(model, b)                              # noqa: E731
        size, iters = POS_PER_BATCH, T["windows_per_epoch"] // T["batch_size"]
    else:
        fwd = lambda b: model(b["x_net"], b["x_env"], b["parent"])             # noqa: E731
        size, iters = T["batch_size"], T["windows_per_epoch"] // T["batch_size"]

    def step():
        b = dA.batch(rng.choice(starts, size))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(b)
        loss, _ = ceres_loss(out, b, cls_w, ls, lst)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
        opt.step()

    model.train()
    it = per_iter(step)
    if window:
        val = lambda: quick_scores(predict_windows(model, dA, "val", cls_w, ls, stride=4), dA)   # noqa: E731
        test = lambda: predict_windows(model, dB, "test")                                       # noqa: E731
    else:
        val = lambda: quick_scores(predict_part(model, dA, "val", cls_w, ls, lst), dA)          # noqa: E731
        test = lambda: predict_part(model, dB, "test")                                          # noqa: E731
    model.eval()
    b1 = dB.batch([t_online(dB)])

    def one():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return fwd(b1)

    return dict(n_params=sum(p.numel() for p in model.parameters()), train_epoch_s=it * iters, iters_per_epoch=iters,
                val_epoch_s=clock(val)[1], test_s=clock(test)[1], online_ms=online_ms(one),
                epochs_run=len(json.loads((R / name / "history.json").read_text())), device="GPU, bf16")


# ------------------------------------------------------------------ GDN
def bench_gdn(name: str) -> dict:
    from baselines.gdn import GDN, abs_errors, all_steps, scores, windows
    cfg = json.loads((R / name / "config.json").read_text())
    model = GDN(IN_DIM).to(DEV)
    model.load_state_dict(torch.load(R / name / "model.pt"))
    dA = WindowData("A", C.LOOKBACK, 1, DEV, **norms(cfg))
    dB = WindowData("B", C.LOOKBACK, 1, DEV, **norms(cfg))
    xA, xB = torch.cat([dA.x_net, dA.x_env], -1), torch.cat([dB.x_net, dB.x_env], -1)
    tr, rng = dA.window_starts("train"), np.random.default_rng(0)
    _, va, _ = all_steps(dA, "val")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def step():
        inp, tgt = windows(xA, torch.as_tensor(rng.choice(tr, 32), device=DEV))
        loss = F.mse_loss(model(inp), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.train()
    it = per_iter(step)
    _, steps, lens = all_steps(dB, "test")
    med, iqr = np.asarray(cfg["median"]), np.asarray(cfg["iqr"])
    t0 = np.array([t_online(dB)])
    return dict(n_params=sum(p.numel() for p in model.parameters()), train_epoch_s=it * 250, iters_per_epoch=250,
                val_epoch_s=clock(lambda: abs_errors(model, xA, va[::4]))[1],
                test_s=clock(lambda: scores(abs_errors(model, xB, steps), med, iqr, lens))[1],
                online_ms=online_ms(lambda: abs_errors(model, xB, t0)), epochs_run=epochs_from_log(name),
                device="GPU, fp32")


# ------------------------------------------------------------------ DeepHit (đặc trưng thủ công trên CPU + MLP)
def bench_deephit(name: str) -> dict:
    from baselines.deephit import ALPHA, Net, make_x, nll_pmf, rank_loss, rows, survival, targets
    from baselines.features import FeatureMaker
    cfg = json.loads((R / name / "config.json").read_text())
    dA = WindowData("A", C.LOOKBACK, 1, "cpu", **norms(cfg))
    dB = WindowData("B", C.LOOKBACK, 1, "cpu", **norms(cfg))

    def features():
        fm = FeatureMaker(dA)
        t, n, c, tr_, ce = rows(dA, "train")
        tv, nv, cv, trv, cev = rows(dA, "val")
        return make_x(fm, t, n, c), targets(tr_, ce), make_x(fm, tv, nv, cv), targets(trv, cev)

    (X, (idx, ev, ok), Xv, (idv, evv, okv)), once = clock(features)
    X, idx, ev = torch.as_tensor(X[ok], device=DEV), idx.to(DEV), ev.to(DEV)
    Xv, idv, evv = torch.as_tensor(Xv[okv], device=DEV), idv.to(DEV), evv.to(DEV)
    net = Net(X.shape[1]).to(DEV)
    net.load_state_dict(torch.load(R / name / "model.pt"))
    opt = torch.optim.AdamW(net.parameters(), lr=C.TRAIN["lr"], weight_decay=C.TRAIN["weight_decay"])

    def epoch():
        net.train()
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 1024):
            j = perm[i:i + 1024]
            phi = net(X[j])
            loss = ALPHA * nll_pmf(phi, idx[j], ev[j]) + (1 - ALPHA) * rank_loss(phi, idx[j], ev[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def val():
        net.eval()
        for i in range(0, len(Xv), 1024):
            phi = net(Xv[i:i + 1024])
            float(ALPHA * nll_pmf(phi, idv[i:i + 1024], evv[i:i + 1024])
                  + (1 - ALPHA) * rank_loss(phi, idv[i:i + 1024], evv[i:i + 1024]))

    epoch()
    fmB = FeatureMaker(dB)

    def test():
        t, n, c, _, _ = rows(dB, "test")
        return survival(net, make_x(fmB, t, n, c), DEV)

    t0 = np.full(C.N_NODES, t_online(dB))
    nodes, cause0 = np.arange(C.N_NODES), np.zeros(C.N_NODES, int)
    return dict(n_params=sum(p.numel() for p in net.parameters()), train_epoch_s=clock(epoch)[1],
                val_epoch_s=clock(val)[1], once_s=once, test_s=clock(test)[1],
                online_ms=online_ms(lambda: survival(net, make_x(fmB, t0, nodes, cause0), DEV)),
                epochs_run=epochs_from_log(name), device="CPU (đặc trưng) + GPU fp32")


# ------------------------------------------------------------------ ActionFormer (ngoại tuyến)
def bench_actionformer(name: str) -> dict:
    from baselines.actionformer import MAX_SEQ, OPT, TRAIN_CFG, Videos, build, predict
    cfg = json.loads((R / name / "config.json").read_text())
    model = build(IN_DIM).to(DEV)
    model.load_state_dict(torch.load(R / name / "model.pt"))
    dA = WindowData("A", C.LOOKBACK, 1, "cpu", **norms(cfg))
    dB = WindowData("B", C.LOOKBACK, 1, "cpu", **norms(cfg))
    vids = Videos(dA, "A")
    runs = [(s, e) for s, e in dA.runs("train") if e - s >= MAX_SEQ]
    opt = torch.optim.AdamW(model.parameters(), lr=OPT["lr"], weight_decay=OPT["weight_decay"])
    rng = np.random.default_rng(0)

    def step():
        batch = []
        for _ in range(OPT["batch"]):
            s0, e0 = runs[rng.integers(len(runs))]
            s = s0 + int(rng.integers(0, e0 - s0 - MAX_SEQ + 1))
            batch.append(vids.item(int(rng.integers(0, C.N_NODES)), s, s + MAX_SEQ, True))
        losses = model(batch)
        opt.zero_grad(set_to_none=True)
        losses["final_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["clip_grad_l2norm"])
        opt.step()

    @torch.no_grad()
    def val():
        model.train()
        for s0, e0 in dA.runs("val"):
            for s in range(s0, e0 - MAX_SEQ + 1, MAX_SEQ):
                float(model([vids.item(n, s, s + MAX_SEQ, True) for n in range(0, C.N_NODES, 5)])["final_loss"])

    model.train()
    it = per_iter(step)
    v = clock(val)[1]
    vB = Videos(dB, "B")
    return dict(n_params=sum(p.numel() for p in model.parameters()), train_epoch_s=it * OPT["iters_per_epoch"],
                iters_per_epoch=OPT["iters_per_epoch"], val_epoch_s=v,
                test_s=clock(lambda: predict(model, vB, dB.runs("test")))[1], online_ms=None,
                epochs_run=epochs_from_log(name), device="GPU, fp32")


# ------------------------------------------------------------------ HGB (CPU) và Kaplan–Meier
def bench_hgb(name: str) -> dict:
    import pickle

    from sklearn.ensemble import HistGradientBoostingClassifier

    from baselines.features import FeatureMaker
    from baselines.hgb import ITERS, N_TRAIN
    from baselines.hgb import predict_part as hgb_predict
    from models.losses import class_weights
    from data.dataset import TRAIN
    cfg = json.loads((R / name / "config.json").read_text())
    dA = WindowData("A", C.LOOKBACK, 1, "cpu", **norms(cfg))
    dB = WindowData("B", C.LOOKBACK, 1, "cpu", **norms(cfg))
    y_all, rng = dA.y.numpy(), np.random.default_rng(C.SEED)

    def features():
        fm = FeatureMaker(dA)
        t = rng.choice(dA.window_starts("train"), N_TRAIN)
        n = rng.integers(0, C.N_NODES, N_TRAIN)
        keep = y_all[t, n] != C.IGNORE
        va = np.concatenate([np.arange(s, e) for s, e in dA.runs("val")])
        return fm(t[keep], n[keep]), y_all[t[keep], n[keep]], fm.grid(va), y_all[va].reshape(-1)

    (X, y, Xv, yv), feat_s = clock(features)
    cw = class_weights(y_all[dA.code == TRAIN]).numpy()
    clf = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, early_stopping=False,
                                         random_state=C.SEED, warm_start=True)

    def grid():                                                    # đúng quy trình huấn luyện: warm start + val
        for it in ITERS:
            clf.set_params(max_iter=it)
            clf.fit(X, y, sample_weight=cw[y])
            clf.predict_proba(Xv[yv != C.IGNORE])

    fit_s = clock(grid)[1]
    best = pickle.loads((R / name / "model.pkl").read_bytes())
    fmB = FeatureMaker(dB)
    t0 = np.array([t_online(dB)])
    return dict(n_params=None, n_trees=int(best.n_iter_ * C.N_CLASSES), once_s=feat_s, train_epoch_s=fit_s,
                val_epoch_s=0.0, epochs_run=1, test_s=clock(lambda: hgb_predict(best, dB, fmB, "test"))[1],
                online_ms=online_ms(lambda: best.predict_proba(fmB.grid(t0))), device="CPU 12 luồng")


def bench_km(name: str) -> dict:
    import pandas as pd

    from evaluation.metrics import KaplanMeierByCause
    from data.dataset import TRAIN
    dA = WindowData("A", C.LOOKBACK, 1, "cpu")
    dB = WindowData("B", C.LOOKBACK, 1, "cpu", norm_net=dA.norm_net, norm_env=dA.norm_env)
    eps = pd.read_parquet(C.CACHE_DIR / "A" / "episodes.parquet")
    tr = dA.code == TRAIN

    def fit():
        e = eps[tr[eps.t0] & tr[eps.t1] & ~eps.censored]
        return KaplanMeierByCause({c: (g.t1 - g.t0 + 1).to_numpy() for c, g in e.groupby("cause")})

    km, fit_s = clock(fit)
    steps = np.concatenate([np.arange(s, e) for s, e in dB.runs("test")])
    y = dB.y.numpy()[steps]
    ti, ni = np.nonzero(y > 0)
    cause, age = y[ti, ni] - 1, dB.age[steps][ti, ni]
    return dict(n_params=None, once_s=fit_s, train_epoch_s=0.0, val_epoch_s=0.0, epochs_run=0,
                test_s=clock(lambda: km(cause, age))[1],
                online_ms=online_ms(lambda: km(cause[:C.N_NODES], age[:C.N_NODES])), device="CPU")


BENCH = dict(base_gdn=bench_gdn, base_deephit=bench_deephit, base_actionformer=bench_actionformer,
             base_hgb=bench_hgb, base_km=bench_km)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    ARGS.iters, ARGS.reps = a.iters, a.reps
    torch.manual_seed(C.SEED)
    for name in a.names:
        src = name.removesuffix("_r1")
        if name != src and (R / src / "efficiency.json").exists() and name.startswith("base_"):
            e = json.loads((R / src / "efficiency.json").read_text())
            e.update(epochs_run=len(json.loads((R / name / "history.json").read_text())), measured_on=src)
        else:
            e = BENCH.get(name, bench_deep)(name)
        e["train_total_min"] = (e.get("once_s", 0.0) + e["epochs_run"] * (e["train_epoch_s"] + e["val_epoch_s"])) / 60
        (R / name).mkdir(exist_ok=True)
        (R / name / "efficiency.json").write_text(json.dumps(e, indent=1, ensure_ascii=False))
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
