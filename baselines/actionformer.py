"""Baseline đơn nhiệm (đầu ra 2): ActionFormer (Zhang, Wu & Li, ECCV 2022), mã gốc ở baselines/actionformer_lib.

Mỗi "video" = chuỗi 58 biến của MỘT nút trên một khúc 2.304 bước (max_seq_len gốc); đợt bất thường của nút là các
"hành động" (5 lớp), toạ độ theo lưới bước [t0, t1 + 1). Cấu hình theo configs/thumos_i3d.yaml (backbone
convTransformer, FPN identity, cửa sổ chú ý 19, lr 1e-4, weight decay 0,05, 30 epoch, warmup 5, cosine, clip 1,0,
soft-NMS). Khác gốc: không EMA, một nhóm tham số AdamW, NMS bằng Python.
ActionFormer NHÌN CẢ TƯƠNG LAI trong khúc ⇒ báo cáo như cận trên ngoại tuyến, không so trực tiếp với mô hình nhân quả.

    python baselines/actionformer.py --name base_actionformer
    python baselines/actionformer.py --name base_actionformer --predict-test
    python baselines/actionformer.py --name af_d256 --set model.embd_dim=256 model.fpn_dim=256 model.head_dim=256

Phản biện M14 (tinh chỉnh lại): --set nhóm.khoá=giá_trị ghi đè MODEL_CFG (model.), TRAIN_CFG (train.) hoặc OPT (opt.);
--seed đổi seed. Cấu hình lưu trong config.json; --predict-test dựng lại đúng cấu hình đã lưu.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.actionformer_lib.modeling import make_meta_arch
from configs import config as C
from data.dataset import Normalizer, WindowData

MAX_SEQ = 2304
MODEL_CFG = dict(backbone_type="convTransformer", fpn_type="identity", backbone_arch=(2, 2, 5), scale_factor=2,
                 max_seq_len=MAX_SEQ, max_buffer_len_factor=6.0, n_head=4, n_mha_win_size=19, embd_kernel_size=3,
                 embd_dim=512, embd_with_ln=True, fpn_dim=512, fpn_with_ln=True, fpn_start_level=0, head_dim=512,
                 regression_range=[(0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 10000)], head_num_layers=3,
                 head_kernel_size=3, head_with_ln=True, use_abs_pe=False, use_rel_pe=False,
                 num_classes=len(C.CAUSES))
TRAIN_CFG = dict(center_sample="radius", center_sample_radius=1.5, loss_weight=1.0, cls_prior_prob=0.01,
                 init_loss_norm=100, clip_grad_l2norm=1.0, head_empty_cls=[], dropout=0.0, droppath=0.1,
                 label_smoothing=0.0)
TEST_CFG = dict(pre_nms_thresh=0.001, pre_nms_topk=2000, iou_threshold=0.1, min_score=0.001, max_seg_num=200,
                nms_method="soft", nms_sigma=0.5, duration_thresh=0.05, multiclass_nms=True, voting_thresh=0.7)
OPT = dict(lr=1e-4, weight_decay=0.05, epochs=30, warmup_epochs=5, batch=8, iters_per_epoch=200)
TRUNC_THRESH = 0.5


def build(in_dim: int, model_cfg: dict | None = None, train_cfg: dict | None = None):
    return make_meta_arch("LocPointTransformer", input_dim=in_dim, train_cfg=train_cfg or TRAIN_CFG, test_cfg=TEST_CFG,
                          **(model_cfg or MODEL_CFG))


def apply_sets(sets: list[str]) -> tuple[dict, dict, dict]:
    groups = dict(model=dict(MODEL_CFG), train=dict(TRAIN_CFG), opt=dict(OPT))
    for kv in sets:
        key, v = kv.split("=")
        g, k = key.split(".")
        assert k in groups[g], key
        groups[g][k] = type(groups[g][k])(float(v) if isinstance(groups[g][k], float) else v)
    return groups["model"], groups["train"], groups["opt"]


class Videos:
    def __init__(self, data: WindowData, block: str):
        self.x = torch.cat([data.x_net, data.x_env], -1).cpu()    # (T, N, F)
        self.eps = pd.read_parquet(C.CACHE_DIR / block / "episodes.parquet")
        self.cause_idx = {c: i for i, c in enumerate(C.CAUSES)}

    def item(self, n: int, s: int, e: int, with_labels: bool) -> dict:
        d = dict(video_id=f"{n}_{s}", feats=self.x[s:e, n].T.contiguous().float(), fps=1.0, duration=float(e - s),
                 feat_stride=1, feat_num_frames=0)
        if with_labels:
            g = self.eps[(self.eps.node_id == n + 1) & (self.eps.t1 >= s) & (self.eps.t0 < e)]
            a, b = g.t0.clip(lower=s).to_numpy(), g.t1.clip(upper=e - 1).to_numpy()
            keep = (b - a + 1) / (g.t1 - g.t0 + 1).to_numpy() >= TRUNC_THRESH
            d["segments"] = torch.as_tensor(np.stack([a - s, b - s + 1], 1)[keep], dtype=torch.float32)
            d["labels"] = torch.as_tensor(g.cause.map(self.cause_idx).to_numpy()[keep], dtype=torch.long)
        return d


@torch.no_grad()
def predict(model, vids: Videos, spans) -> pd.DataFrame:
    model.eval()
    rows = []
    for s0, e0 in spans:
        for s in range(s0, e0, MAX_SEQ):
            e = min(s + MAX_SEQ, e0)
            for n in range(C.N_NODES):
                r = model([vids.item(n, s, e, False)])[0]
                for (a, b), sc, lab in zip(r["segments"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
                    t0, t1 = s + int(round(a)), s + int(round(b)) - 1
                    if t1 >= t0:
                        rows.append((n + 1, C.CAUSES[lab], t0, t1, sc))
    return pd.DataFrame(rows, columns=["node_id", "cause", "t0", "t1", "score"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_actionformer")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    in_dim = sum(len(v) for v in C.VIEWS.values()) + len(C.ENV)
    if args.predict_test:
        cfg = json.loads((out / "config.json").read_text())
        mc = {**MODEL_CFG, **{k: v for k, v in cfg["model_cfg"].items() if k != "regression_range"}}
        model = build(in_dim, mc, {**TRAIN_CFG, **cfg["train_cfg"]}).to(dev)
        data = WindowData("B", C.LOOKBACK, 1, "cpu", Normalizer(cfg["norm_net"]), Normalizer(cfg["norm_env"]))
        model.load_state_dict(torch.load(out / "model.pt"))
        predict(model, Videos(data, "B"), data.runs("test")).to_parquet(out / "pred_test.parquet")
        return

    model_cfg, train_cfg, OPT_ = apply_sets(args.set)
    model = build(in_dim, model_cfg, train_cfg).to(dev)
    data = WindowData("A", C.LOOKBACK, 1, "cpu")
    vids = Videos(data, "A")
    train_runs = [(s, e) for s, e in data.runs("train") if e - s >= MAX_SEQ]
    val_runs = data.runs("val")
    OPT = OPT_
    opt = torch.optim.AdamW(model.parameters(), lr=OPT["lr"], weight_decay=OPT["weight_decay"])
    total = OPT["epochs"] * OPT["iters_per_epoch"]
    warm = OPT["warmup_epochs"] * OPT["iters_per_epoch"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (total - warm))))
    rng = np.random.default_rng(args.seed)
    lens = np.array([e - s - MAX_SEQ + 1 for s, e in train_runs], float)
    best, hist = np.inf, []
    for ep in range(OPT["epochs"]):
        model.train()
        tic, run = time.time(), []
        for _ in range(OPT["iters_per_epoch"]):
            batch = []
            for _ in range(OPT["batch"]):
                r = rng.choice(len(train_runs), p=lens / lens.sum())
                s = train_runs[r][0] + int(rng.integers(0, lens[r]))
                batch.append(vids.item(int(rng.integers(0, C.N_NODES)), s, s + MAX_SEQ, True))
            losses = model(batch)
            opt.zero_grad(set_to_none=True)
            losses["final_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["clip_grad_l2norm"])
            opt.step()
            sched.step()
            run.append(float(losses["final_loss"]))
        # chọn epoch: loss trên các khúc val (cùng hàm loss gốc, bật chế độ train của head nhưng không cập nhật)
        vl = []
        with torch.no_grad():
            model.train()
            for s0, e0 in val_runs:
                for s in range(s0, e0 - MAX_SEQ + 1, MAX_SEQ):
                    vl.append(float(model([vids.item(n, s, s + MAX_SEQ, True) for n in range(0, C.N_NODES, 5)])
                                    ["final_loss"]))
        hist.append(dict(epoch=ep, train_loss=float(np.mean(run)), val_loss=float(np.mean(vl)), sec=time.time() - tic))
        print(json.dumps(hist[-1]), flush=True)
        if hist[-1]["val_loss"] < best:
            best = hist[-1]["val_loss"]
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt"))
    predict(model, vids, val_runs).to_parquet(out / "pred_val.parquet")
    (out / "config.json").write_text(json.dumps(dict(model="actionformer", model_cfg=model_cfg, train_cfg=train_cfg,
                                                     test_cfg=TEST_CFG, opt=OPT, sets=args.set, seed=args.seed,
                                                     norm_net=data.norm_net.stats,
                                                     norm_env=data.norm_env.stats), indent=1, default=str))
    (out / "best.json").write_text(json.dumps(min(hist, key=lambda r: r["val_loss"])))


if __name__ == "__main__":
    main()
