"""Thí nghiệm continual learning: khối A (PHY LR-WPAN đã vá) → khối B (PHY gốc).

Xuất phát từ trọng số CERES đã chọn trên val A. Dữ liệu thích nghi = 20 % đầu khối B, chia tiếp: 85 % đầu học,
vùng đệm 168 bước, 15 % cuối làm val thích nghi (chọn epoch). Test = 80 % cuối khối B (chung với mọi kết quả).
"Không thích nghi" (zero-shot) chính là lượt CERES gốc trên test — không cần chạy lại.

Phương pháp:
  finetune — học thẳng trên dữ liệu thích nghi.
  ewc      — + λ/2 · Σ F_i (θ_i − θ*_i)², F = Fisher đường chéo ước lượng trên train A (Kirkpatrick et al., 2017).
  replay   — mỗi batch nửa cửa sổ thích nghi, nửa cửa sổ train A.
Mức quên đo trên val A (predict.py --part val với lượt CL).

Đối chứng thêm theo phản biện M19:
  continue_A — cùng ngân sách nhưng học tiếp trên train A (không thấy B), chọn epoch theo loss val A: tách phần lợi ích
               do "huấn luyện thêm" khỏi phần do dữ liệu chế độ mới.
  lwf        — fine-tune trên B + chưng cất (KL, T = 2) đầu ra trạng thái của mô hình cũ (Li & Hoiem, 2017).
  scratch_B  — khởi tạo mới, chỉ học trên dữ liệu thích nghi B (lịch huấn luyện gốc của train.py).
  scratch_AB — khởi tạo mới, mỗi batch nửa train A, nửa thích nghi B (lịch gốc).
  --adapt-frac f — chỉ dùng f đầu (theo thời gian) của phần thích nghi để học (vd. 0,01 hay 0,05).
  der        — DER++ (Buzzega et al., 2020): fine-tune trên B + bộ đệm cố định DER_BUFFER cửa sổ train A; trên bộ đệm
               thêm α·MSE(logit hiện tại, logit của mô hình gốc) (trạng thái + hazard) và β·mất mát CERES với nhãn A.
               Logit "lưu trong bộ đệm" = logit của mô hình gốc (bộ đệm cố định ⇒ tính lại mỗi lần là tương đương).
  dann       — DANN (Ganin et al., 2016) có nhãn hai miền: mỗi batch nửa train A, nửa thích nghi B (đều có nhãn) + bộ
               phân loại miền A/B trên biểu diễn trước head (đầu ra end_conv_1) qua lớp đảo gradient, hệ số tăng dần
               2/(1 + e^(−10p)) − 1, trọng số --dann-lambda.
  dann_unsup — DANN đúng nghĩa thích nghi miền KHÔNG giám sát: nhãn chỉ từ A; dữ liệu thích nghi B chỉ vào bộ phân loại
               miền (không dùng nhãn B khi học). Chọn epoch vẫn theo loss adapt_val (có nhãn) như mọi phương pháp.

Mô hình cửa sổ (TimesNet, iTransformer, PA-DCL — train_window.py) dùng đúng cách lấy mẫu của train_window.py: mỗi lô
POS_PER_BATCH vị trí × 40 nút, cửa sổ 96 bước → bước cuối, chọn epoch trên adapt_val với bước trượt 4. Hỗ trợ
finetune / ewc / replay / continue_A (không scratch, LwF, DER, DANN).

    python train_cl.py --init reg_r5_all --method ewc --ewc-lambda 100 --name cl_ewc_100
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch

from configs import config as C
from data.dataset import ADAPT, ADAPT_VAL, PURGE_CODE, TRAIN, Normalizer, WindowData
from evaluation.runner import predict_part, quick_scores
from models.losses import ceres_loss
import os

from models.factory import DENSE_MODELS
from predict import load_model, set_graph

ADAPT_VAL_FRAC = 0.15
DER_BUFFER = 500                                                  # số cửa sổ train A trong bộ đệm DER++


class GradReverse(torch.autograd.Function):
    """Lớp đảo gradient của DANN: xuôi = đồng nhất, ngược = −coef · gradient."""

    @staticmethod
    def forward(ctx, x, coef):
        ctx.coef = coef
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coef * g, None
CL_TRAIN = dict(lr=1e-4, epochs=20, windows_per_epoch=1000, patience=5, batch_size=16, fisher_batches=100)


def apply_cl_split(data: WindowData) -> None:
    """Trong phần adapt của khối B: 85 % đầu = adapt (học), vùng đệm, 15 % cuối = adapt_val."""
    idx = np.flatnonzero(data.code == ADAPT)
    cut = idx[0] + int(len(idx) * (1 - ADAPT_VAL_FRAC))
    data.code[cut:idx[-1] + 1] = ADAPT_VAL
    data.code[cut:cut + C.PURGE] = PURGE_CODE


def fisher_diag(model, dataA: WindowData, cls_w, lam_surv: float, n_batches: int, rng, fwd=None,
                n_pos: int | None = None) -> dict:
    model.eval()                                                  # BatchNorm cố định khi ước lượng Fisher
    F = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    starts = dataA.window_starts("train")
    fwd = fwd or (lambda b: model(b["x_net"], b["x_env"], b["parent"]))
    for _ in range(n_batches):
        b = dataA.batch(rng.choice(starts, n_pos or CL_TRAIN["batch_size"]))
        model.zero_grad(set_to_none=True)
        out = fwd(b)
        loss, _ = ceres_loss(out, b, cls_w, lam_surv)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                F[n] += p.grad.detach() ** 2 / n_batches
    return F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--method", choices=["finetune", "ewc", "replay", "continue_A", "lwf", "scratch_B", "scratch_AB",
                                         "der", "dann", "dann_unsup"], required=True)
    ap.add_argument("--der-alpha", type=float, default=0.5)
    ap.add_argument("--der-beta", type=float, default=0.5)
    ap.add_argument("--dann-lambda", type=float, default=0.1)
    ap.add_argument("--adapt-frac", type=float, default=1.0, help="phần đầu (theo thời gian) của dữ liệu thích nghi dùng để học")
    ap.add_argument("--lwf-lambda", type=float, default=1.0)
    ap.add_argument("--ewc-lambda", type=float, default=0.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=C.SEED, help="seed huấn luyện (lấy mẫu cửa sổ)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    out_dir = C.RESULTS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, cfg0 = load_model(args.init, dev)
    scratch = args.method.startswith("scratch")
    window = cfg0["model"] not in DENSE_MODELS                    # TimesNet / iTransformer / PA-DCL
    assert not (window and args.method not in ("finetune", "ewc", "replay", "continue_A")), args.method
    if window:
        from train_window import POS_PER_BATCH, forward_windows, predict_windows
        fwd = lambda b: forward_windows(model, b)                  # noqa: E731
    else:
        fwd = lambda b: model(b["x_net"], b["x_env"], b["parent"])  # noqa: E731
    if scratch:                                                   # khởi tạo mới, cùng kiến trúc / cờ với lượt gốc
        from models.factory import build
        torch.manual_seed(args.seed)
        view_sizes = {k: len(v) for k, v in C.VIEWS.items()}
        model = build(cfg0["model"], view_sizes, cfg0["flags"], cfg0.get("arch_cfg", {}), cfg0["train_cfg"]).to(dev)
    old = copy.deepcopy(model).eval() if args.method in ("lwf", "der") else None
    rf = model.receptive_field
    norms = dict(norm_net=Normalizer(cfg0["norm_net"]), norm_env=Normalizer(cfg0["norm_env"]))
    out_steps = 1 if window else C.OUT_STEPS
    dataA = WindowData("A", rf, out_steps, dev, **norms)
    dataB = WindowData("B", rf, out_steps, dev, **norms)
    apply_cl_split(dataB)
    if args.adapt_frac < 1.0:                                     # chỉ giữ phần đầu của dữ liệu thích nghi để học
        idx = np.flatnonzero(dataB.code == ADAPT)
        keep = max(int(math.ceil(len(idx) * args.adapt_frac)), out_steps)
        dataB.code[idx[keep:]] = PURGE_CODE
    cls_w = torch.as_tensor(cfg0["class_weights"], device=dev)
    lam_surv, lam_state = cfg0["lambda_surv"], cfg0["lambda_state"]

    # B có topo khác A (CERES_TEST_GRAPH=B): mỗi lần đưa dữ liệu vào, đặt đồ thị cố định theo khối của dữ liệu đó
    g = (lambda blk: set_graph(model, blk)) if os.environ.get("CERES_TEST_GRAPH") == "B" else (lambda blk: None)
    assert not (os.environ.get("CERES_TEST_GRAPH") == "B" and args.method in ("lwf", "der")), "chưa đặt đồ thị cho mô hình cũ"
    theta_star = {n: p.detach().clone() for n, p in model.named_parameters()}
    g("A")
    F = (fisher_diag(model, dataA, cls_w, lam_surv, CL_TRAIN["fisher_batches"], rng, fwd,
                     POS_PER_BATCH if window else None) if args.method == "ewc" else None)

    cfg = {k: cfg0.get(k, {} if k in ("flags", "arch_cfg") else None)          # mô hình cửa sổ không có arch_cfg
           for k in ("model", "reg", "flags", "lambda_surv", "lambda_state", "receptive_field", "class_weights",
                     "arch_cfg", "train_cfg")}
    sched_cfg = (dict(lr=cfg0["train_cfg"]["lr"], epochs=cfg0["train_cfg"]["epochs"], batch_size=cfg0["train_cfg"]["batch_size"],
                      windows_per_epoch=cfg0["train_cfg"]["windows_per_epoch"], patience=cfg0["train_cfg"]["patience"])
                 if scratch else CL_TRAIN)
    cfg.update(init_from=args.init, seed=args.seed, cl_method=args.method, ewc_lambda=args.ewc_lambda, cl_train=sched_cfg,
               code_override=True, adapt_val_frac=ADAPT_VAL_FRAC, adapt_frac=args.adapt_frac, lwf_lambda=args.lwf_lambda,
               der_alpha=args.der_alpha, der_beta=args.der_beta, der_buffer=DER_BUFFER, dann_lambda=args.dann_lambda)
    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    S = sched_cfg
    dann = args.method in ("dann", "dann_unsup")
    params = list(model.parameters())
    if dann:                                                      # bộ phân loại miền trên z (B, E, N, L) của CERES
        E = model.end_conv_1.out_channels
        disc = torch.nn.Sequential(torch.nn.Conv2d(E, 64, 1), torch.nn.ReLU(), torch.nn.Conv2d(64, 1, 1)).to(dev)
        params += list(disc.parameters())
        feats = {}
        model.end_conv_1.register_forward_hook(lambda m, i, o: feats.__setitem__("z", torch.relu(o)))
    opt = torch.optim.AdamW(params, lr=S["lr"], weight_decay=cfg0["train_cfg"]["weight_decay"])
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=S["epochs"]) if scratch else None
    ad_starts, a_starts = dataB.window_starts("adapt"), dataA.window_starts("train")
    buf = rng.choice(a_starts, DER_BUFFER, replace=False) if args.method == "der" else None
    bs = S["batch_size"]
    nb = POS_PER_BATCH if window else bs                          # số vị trí mỗi lô (cửa sổ: × 40 nút)

    def pred(data, part, **kw):
        if window:                                                # như train_window.py: chọn epoch với bước trượt 4
            return predict_windows(model, data, part, cls_w, lam_surv, stride=4, keep_hazard=kw.get("keep_hazard", True))
        return predict_part(model, data, part, cls_w, lam_surv, lam_state, **kw)
    n_steps, step = S["epochs"] * (S["windows_per_epoch"] // bs), 0
    best, bad, hist = np.inf, 0, []
    for ep in range(S["epochs"]):
        model.train()
        tic, run = time.time(), []
        for _ in range(S["windows_per_epoch"] // bs):
            if args.method in ("replay", "scratch_AB", "dann", "dann_unsup"):
                batches = [dataB.batch(rng.choice(ad_starts, nb // 2)), dataA.batch(rng.choice(a_starts, nb // 2))]
            elif args.method == "continue_A":
                batches = [dataA.batch(rng.choice(a_starts, nb))]
            else:
                batches = [dataB.batch(rng.choice(ad_starts, nb))]
            loss = 0.0
            dom = []
            for j, b in enumerate(batches):
                g("A" if args.method == "continue_A" or j == 1 else "B")    # j = 0: lô B, j = 1: lô A
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = fwd(b)
                if dann:
                    dom.append((feats["z"], float(j == 0)))               # j = 0: miền B, j = 1: miền A
                if args.method == "dann_unsup" and j == 0:
                    continue                                              # không dùng nhãn B
                w_sup = 1.0 if args.method == "dann_unsup" else 1.0 / len(batches)
                loss = loss + ceres_loss(out, b, cls_w, lam_surv, lam_state)[0] * w_sup
                if args.method == "lwf":                            # LwF: giữ phân phối trạng thái của mô hình cũ
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        t_logit = old(b["x_net"], b["x_env"], b["parent"])["state"].float()
                    T_kd = 2.0
                    kd = torch.nn.functional.kl_div(torch.log_softmax(out["state"].float() / T_kd, -1),
                                                    torch.softmax(t_logit / T_kd, -1), reduction="none").sum(-1)
                    loss = loss + args.lwf_lambda * T_kd ** 2 * kd.mean() / len(batches)
            if dann:                                                  # đảo gradient, hệ số tăng dần theo tiến trình
                coef = 2.0 / (1.0 + math.exp(-10.0 * step / n_steps)) - 1.0
                l_dom = 0.0
                for z, lab in dom:
                    logit = disc(GradReverse.apply(z.float(), coef))
                    l_dom = l_dom + torch.nn.functional.binary_cross_entropy_with_logits(
                        logit, torch.full_like(logit, lab)) / len(dom)
                loss = loss + args.dann_lambda * l_dom
            if buf is not None:                                       # DER++ trên bộ đệm A
                bb = dataA.batch(rng.choice(buf, bs))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ob = model(bb["x_net"], bb["x_env"], bb["parent"])
                    with torch.no_grad():
                        tb = old(bb["x_net"], bb["x_env"], bb["parent"])
                mse = (torch.nn.functional.mse_loss(ob["state"].float(), tb["state"].float())
                       + torch.nn.functional.mse_loss(ob["hazard"].float(), tb["hazard"].float()))
                loss = loss + args.der_alpha * mse + args.der_beta * ceres_loss(ob, bb, cls_w, lam_surv, lam_state)[0]
            step += 1
            if F is not None:
                loss = loss + args.ewc_lambda / 2 * sum((F[n] * (p - theta_star[n]) ** 2).sum()
                                                        for n, p in model.named_parameters() if n in F)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg0["train_cfg"]["grad_clip"])
            opt.step()
            run.append(loss.item())
        if lr_sched is not None:
            lr_sched.step()
        sel_data, sel_part = (dataA, "val") if args.method == "continue_A" else (dataB, "adapt_val")
        g("A" if sel_data is dataA else "B")
        q = quick_scores(pred(sel_data, sel_part, keep_hazard=True), sel_data)
        row = dict(epoch=ep, train_loss=float(np.mean(run)), **{f"adapt_val_{k}": v for k, v in q.items()},
                   sec=time.time() - tic)
        hist.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if q["loss"] < best:
            best, bad = q["loss"], 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad += 1
            if bad >= S["patience"]:
                break
    model.load_state_dict(torch.load(out_dir / "model.pt"))
    g("A")
    qa = quick_scores(pred(dataA, "val"), dataA)
    b = min(hist, key=lambda r: r["adapt_val_loss"])
    b.update({f"A_val_{k}": v for k, v in qa.items()})
    b["select_score"] = (b["adapt_val_loss"] + qa["loss"]) / 2   # chọn λ của EWC: cân bằng dẻo / ổn định
    (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
    (out_dir / "best.json").write_text(json.dumps(b, indent=1))
    print(f"[{args.name}] xong — epoch {b['epoch']} · loss adapt_val {b['adapt_val_loss']:.4f} · loss val A {qa['loss']:.4f}")


if __name__ == "__main__":
    main()
