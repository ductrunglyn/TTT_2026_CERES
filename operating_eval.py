"""Nhận xét 7 và 8: cảnh báo ở điểm vận hành chọn trên validation, và tiên lượng trên cùng quần thể.

7. Ngưỡng mở cảnh báo θ: nhãn bước = nguyên nhân có xác suất lớn nhất nếu 1 − p(bình thường) ≥ θ, ngược lại bình
   thường; bộ giải mã đợt (khe, độ dài tối thiểu M_c) giữ như đã chọn trên validation; cảnh báo mở khi đoạn dự đoán
   đã dài M_c bước (stream_eval.py). Quét θ trên VALIDATION khối A, chọn trước hai điểm vận hành:
     * recall mục tiêu 0,80: θ có ít cảnh báo giả nhất trong các θ đạt recall val ≥ 0,80;
     * ngân sách 0,40 cảnh báo giả / nút–ngày: θ có recall val cao nhất trong các θ có cảnh báo giả val ≤ 0,40.
   Áp đúng θ đó lên 10 đoạn test. Báo kèm điểm mặc định (argmax, như Bảng 10), phân vị độ trễ theo nguyên nhân,
   và tách "đầu đợt dựng lại ngoại tuyến" (t0 của đợt giải mã, ghi lùi) khỏi "lúc phát cảnh báo" (τ).
8. Tiên lượng tại cùng đợt, cùng mốc: với mỗi đợt tham chiếu mà CẢ HAI mô hình đều ghép được (điểm mặc định), mốc =
   cảnh báo muộn hơn của hai mô hình + k bước; đủ điều kiện nếu đợt còn mở tại mốc. Hai mô hình dự báo (hỗn hợp nguyên
   nhân) tại cùng nút, cùng bước. Báo tỉ lệ đủ điều kiện. Thêm: T3 trên mọi nút–bước bất thường thật tính theo bước
   (như Bảng 9) và tính ĐỀU THEO ĐỢT (trọng số 1 / số bước của đợt; C-index trên một bước rút ngẫu nhiên mỗi đợt,
   trung bình 20 lần rút).

    python operating_eval.py                       → results/OPERATING.md, OPERATING.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from configs import config as C
from data.dataset import Normalizer, WindowData
from decode.episodes import clip_gt, decode
from evaluation.metrics import EDGES, c_index, expected_remaining, median_from_surv, survival
from evaluation.runner import predict_part
from models.losses import survival_curve
from predict import load_model, norm_source
from report import Truth, part_steps, runs_of_steps, test_blocks
from stream_eval import OFFSETS, alert_time, mixture_surv, pairs

R = C.RESULTS_DIR
MODELS = [("CERES", "reg_r1_wd"), ("Graph WaveNet cỡ gốc", "base_gwnet_r1"), ]
THETAS = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
RECALL_TARGET, BUDGET = 0.80, 0.40
PCT = (25, 50, 75, 90)


# ------------------------------------------------------------------ suy luận
def infer(name: str, block: str, part: str, hazard: bool) -> dict:
    from models.factory import DENSE_MODELS
    model, cfg = load_model(name, "cuda")
    ns = norm_source(cfg, name)
    window = cfg["model"] not in DENSE_MODELS                   # TimesNet, iTransformer, PA-DCL: cửa sổ → bước cuối
    data = WindowData(block, model.receptive_field, 1 if window else C.OUT_STEPS, "cuda", Normalizer(ns["norm_net"]),
                      Normalizer(ns["norm_env"]), env_input=cfg.get("flags", {}).get("env_input", "all"),
                      drop_channels=tuple(cfg.get("flags", {}).get("drop_channels", ())))
    if window:
        from train_window import predict_windows
        pr = predict_windows(model, data, part, keep_hazard=hazard)
    else:
        pr = predict_part(model, data, part, keep_hazard=hazard)
    del model, data
    torch.cuda.empty_cache()
    return dict(t=pr["t"], prob=pr["prob"].astype(np.float16), hazard=pr["hazard"])


def labels(prob: np.ndarray, theta: float | None) -> np.ndarray:
    p = prob.astype(np.float32)
    if theta is None:
        return p.argmax(-1)
    return np.where(1 - p[..., 0] >= theta, 1 + p[..., 1:].argmax(-1), 0)


def stream(steps: np.ndarray, inf: dict, lab_all: np.ndarray, dec: dict) -> pd.DataFrame:
    out = []
    for s, e in runs_of_steps(steps):
        lab = lab_all[np.searchsorted(inf["t"], s):np.searchsorted(inf["t"], e)]
        d = decode(lab, t_offset=s, gap=dec["gap"], min_len=dec["min_len"])
        d["alert"] = alert_time(lab, s, d, dec["min_len"]) if len(d) else []
        out.append(d)
    return pd.concat(out, ignore_index=True)


def detect_metrics(pred: pd.DataFrame, gt: pd.DataFrame, n_steps: int) -> tuple[dict, list]:
    mp = pairs(pred, gt, True)
    n_days = n_steps * C.N_NODES / 288
    r = dict(recall=len(mp) / max(len(gt), 1), precision=len(mp) / max(len(pred), 1),
             fa=(len(pred) - len(mp)) / n_days)
    pi, gi = (np.asarray(x) for x in zip(*mp)) if mp else (np.zeros(0, int), np.zeros(0, int))
    delay = pred.alert.to_numpy()[pi] - gt.t0.to_numpy()[gi]
    off = pred.t0.to_numpy()[pi] - gt.t0.to_numpy()[gi]
    if len(delay):
        r.update({f"delay_p{q}": float(np.percentile(delay, q)) for q in PCT})
        r["offline_start_median"] = float(np.median(off))
    for c in C.CAUSES:
        mc = pred.cause.to_numpy()[pi] == c
        n_gt, n_pr = int((gt.cause == c).sum()), int((pred.cause == c).sum())
        r[f"recall_{c}"] = int(mc.sum()) / max(n_gt, 1)
        r[f"precision_{c}"] = int(mc.sum()) / max(n_pr, 1)
        r[f"fa_{c}"] = (n_pr - int(mc.sum())) / n_days
        if mc.sum() >= 5:
            r.update({f"delay_p{q}_{c}": float(np.percentile(delay[mc], q)) for q in PCT})
            r[f"offline_start_median_{c}"] = float(np.median(off[mc]))
    return r, mp


def summarize(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])], float)
        if len(v):
            out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    return out


# ------------------------------------------------------------------ T3 tính đều theo đợt
def episode_index(tr: Truth) -> np.ndarray:
    ep = np.full(tr.y.shape, -1, np.int64)
    for i, (n, t0, t1) in enumerate(zip(tr.episodes.node_id.to_numpy() - 1, tr.episodes.t0, tr.episodes.t1)):
        ep[t0:t1 + 1, n] = i
    return ep


def episode_weighted(surv: np.ndarray, t_rem: np.ndarray, cens: np.ndarray, eid: np.ndarray, rng) -> dict:
    """IBS và MAE với trọng số 1 / số bước của đợt; C-index trung bình 20 lần rút một bước mỗi đợt."""
    _, inv, cnt = np.unique(eid, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    event = ~cens
    brier = []
    for k, h in enumerate(EDGES):
        known = event | (t_rem > h)
        ended = (t_rem[known] <= h).astype(float)
        brier.append(np.average((1 - ended - surv[known, k]) ** 2, weights=w[known]))
    med = median_from_surv(surv)
    unc = event & (t_rem <= C.MAX_EPISODE)
    mae = float(np.average(np.abs(med[unc] - t_rem[unc]), weights=w[unc]))
    risk = -expected_remaining(surv)
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    ci = []
    for _ in range(20):
        pick = order[starts + (rng.random(len(cnt)) * cnt).astype(int)]
        ci.append(c_index(risk[pick], t_rem[pick], event[pick], n_pairs=100_000))
    return dict(c_index=float(np.nanmean(ci)), ibs=float(np.mean(brier)), mae_median=mae)


def true_cause_surv(haz: np.ndarray, y: np.ndarray) -> np.ndarray:
    return survival_curve(torch.as_tensor(haz[np.arange(len(y)), y - 1].astype(np.float32))).numpy()


# ------------------------------------------------------------------ chính
def main() -> None:
    trA, trB = Truth("A"), Truth("B")
    va = part_steps(trA, "val")
    gt_val = clip_gt(trA.episodes, runs_of_steps(va)).reset_index(drop=True)
    blocks = test_blocks(part_steps(trB, "test"))
    gts = [clip_gt(trB.episodes, runs_of_steps(b)).reset_index(drop=True) for b in blocks]
    eid_all = episode_index(trB)
    res, test_inf, test_streams = {}, {}, {}
    for label, name in MODELS:
        dec = json.loads((R / name / "report.json").read_text())["decoder"]
        iv = infer(name, "A", "val", hazard=False)
        curve = {}
        for th in THETAS:
            r, _ = detect_metrics(stream(va, iv, labels(iv["prob"], th), dec), gt_val, len(va))
            curve[th] = dict(recall=r["recall"], fa=r["fa"], precision=r["precision"])
        del iv
        ok_r = [th for th in THETAS if curve[th]["recall"] >= RECALL_TARGET]
        th_r = min(ok_r, key=lambda th: curve[th]["fa"]) if ok_r else max(THETAS, key=lambda th: curve[th]["recall"])
        ok_b = [th for th in THETAS if curve[th]["fa"] <= BUDGET]
        th_b = max(ok_b, key=lambda th: curve[th]["recall"]) if ok_b else min(THETAS, key=lambda th: curve[th]["fa"])
        it = infer(name, "B", "test", hazard=True)
        test_inf[label] = it
        points = dict(default=None, recall_target=th_r, budget=th_b)
        out = dict(run=name, val_curve=curve, theta=dict(recall_target=th_r, budget=th_b), test={}, blocks={})
        for pt, th in points.items():
            lab_all = labels(it["prob"], th)
            rows, streams = [], []
            for b, gt in zip(blocks, gts):
                pred = stream(b, it, lab_all, dec)
                r, mp = detect_metrics(pred, gt, len(b))
                rows.append(r)
                streams.append((pred, mp))
            out["blocks"][pt], out["test"][pt] = rows, summarize(rows)
            if pt == "default":
                test_streams[label] = streams
        # T3 trên mọi nút–bước bất thường thật: theo bước và đều theo đợt, head nguyên nhân thật và hỗn hợp
        rng = np.random.default_rng(C.SEED)
        rows_t3 = []
        for b in blocks:
            y = trB.y[b]
            ti, ni = np.nonzero(y > 0)
            st = b[ti]
            pos = np.searchsorted(it["t"], st)
            haz, prob = it["hazard"][pos, ni], it["prob"][pos, ni].astype(np.float32)
            t_rem, cens, eid = trB.t_rem[st, ni].astype(np.int64), trB.cens[st, ni], eid_all[st, ni]
            row = {}
            for tag, sv in (("true", true_cause_surv(haz, y[ti, ni])), ("mix", mixture_surv(prob, haz))):
                s_step = survival(sv, t_rem, cens)
                s_ep = episode_weighted(sv, t_rem, cens, eid, rng)
                row.update({f"{m}_{tag}_step": s_step[m] for m in ("c_index", "ibs", "mae_median")})
                row.update({f"{m}_{tag}_ep": s_ep[m] for m in ("c_index", "ibs", "mae_median")})
            rows_t3.append(row)
        out["t3_blocks"], out["t3"] = rows_t3, summarize(rows_t3)
        res[label] = out
        t = out["test"]
        print(label, "θ", th_r, th_b, {pt: (round(t[pt]["recall"]["mean"], 3), round(t[pt]["fa"]["mean"], 3))
                                      for pt in points}, flush=True)

    # 8. cùng đợt, cùng mốc (điểm mặc định)
    common = {}
    ref = MODELS[0][0]
    for other, _ in MODELS[1:]:
        rows = []
        for bi, (b, gt) in enumerate(zip(blocks, gts)):
            (pa, ma), (pb, mb) = test_streams[ref][bi], test_streams[other][bi]
            al_a = {g: pa.alert.iat[p] for p, g in ma}
            al_b = {g: pb.alert.iat[p] for p, g in mb}
            both = sorted(set(al_a) & set(al_b))
            row = dict(n_gt=len(gt), n_both=len(both), elig_a_own={}, elig_b_own={})
            for k in OFFSETS:
                g = np.array(both, int)
                anchor = np.array([max(al_a[x], al_b[x]) for x in both], int) + k
                ok = (anchor <= gt.t1.to_numpy()[g]) & (anchor <= b[-1]) if len(g) else np.zeros(0, bool)
                g, anchor = g[ok], anchor[ok]
                row[f"elig@{k}"] = len(g) / max(len(gt), 1)
                for lab_, al in ((ref, al_a), (other, al_b)):
                    own = np.array([al[x] + k for x in al], int)
                    gg = np.array(list(al), int)
                    row[f"elig_own_{'a' if lab_ == ref else 'b'}@{k}"] = (
                        float(np.mean(own <= gt.t1.to_numpy()[gg])) * len(gg) / max(len(gt), 1) if len(gg) else 0.0)
                if len(g) < 20:
                    continue
                nd = gt.node_id.to_numpy()[g] - 1
                t_rem, cens = trB.t_rem[anchor, nd].astype(np.int64), trB.cens[anchor, nd]
                for tag, lab_ in (("a", ref), ("b", other)):
                    it = test_inf[lab_]
                    pos = np.searchsorted(it["t"], anchor)
                    sv = survival(mixture_surv(it["prob"][pos, nd].astype(np.float32), it["hazard"][pos, nd]),
                                  t_rem, cens)
                    row.update({f"{m}_{tag}@{k}": sv[m] for m in ("c_index", "ibs", "mae_median")})
            rows.append(row)
        common[other] = dict(blocks=rows, test=summarize([{k: v for k, v in r.items() if not isinstance(v, dict)}
                                                         for r in rows]))
    (R / "OPERATING.json").write_text(json.dumps(dict(models=res, common=common), indent=1, ensure_ascii=False,
                                                 default=float))
    write_md(res, common)


# ------------------------------------------------------------------ bảng
def cell(s: dict, k: str, d: int = 3) -> str:
    return f"{s[k]['mean']:.{d}f} ± {s[k]['std']:.{d}f}" if k in s else "—"


def paired(a_rows: list[dict], b_rows: list[dict], k: str, lower: bool = False, d: int = 3) -> str:
    v = np.array([a[k] - b[k] for a, b in zip(a_rows, b_rows) if a.get(k) is not None and b.get(k) is not None])
    if len(v) < 2:
        return "—"
    return f"{v.mean():+.{d}f} ± {v.std(ddof=1):.{d}f} ({int(((v < 0) if lower else (v > 0)).sum())}/{len(v)})"


def write_md(res: dict, common: dict) -> None:
    names = list(res)
    ref = names[0]
    L = ["# Nhận xét 7–8: cảnh báo ở điểm vận hành chọn trên validation, tiên lượng trên cùng quần thể\n",
         "Test khối B, 10 đoạn; trung bình ± độ lệch chuẩn qua đoạn. θ = ngưỡng mở cảnh báo trên 1 − p(bình thường) "
         f"(nhãn = nguyên nhân có xác suất lớn nhất khi vượt θ). Điểm vận hành chọn trên VALIDATION khối A, định trước: "
         f"recall {RECALL_TARGET:.2f} (ít cảnh báo giả nhất trong các θ đạt recall) và ngân sách {BUDGET:.2f} cảnh báo "
         "giả / nút–ngày (recall cao nhất trong ngân sách). 'Mặc định' = argmax, như Bảng 10. Độ trễ tính bằng bước "
         "5 phút, từ khởi phát thật tới lúc PHÁT cảnh báo τ.\n",
         "\n## 7.1 θ chọn trên validation\n",
         "| Mô hình | θ (recall 0,80) | recall / cảnh báo giả val | θ (ngân sách 0,40) | recall / cảnh báo giả val |",
         "|---|---|---|---|---|"]
    for n in names:
        th = res[n]["theta"]
        cr, cb = res[n]["val_curve"][th["recall_target"]], res[n]["val_curve"][th["budget"]]
        L.append(f"| {n} | {th['recall_target']} | {cr['recall']:.3f} / {cr['fa']:.3f} | {th['budget']} | "
                 f"{cb['recall']:.3f} / {cb['fa']:.3f} |")
    for pt, title in (("default", "điểm mặc định (argmax)"), ("recall_target", "θ chọn cho recall 0,80"),
                      ("budget", "θ chọn cho ngân sách 0,40 cảnh báo giả / nút–ngày")):
        L += [f"\n## 7.2 Test — {title}\n",
              "| Mô hình | Recall ↑ | Precision ↑ | Cảnh báo giả / nút–ngày ↓ | Trễ P25 | Trễ P50 ↓ | Trễ P75 | Trễ P90 ↓ | "
              "Đầu đợt dựng lại ngoại tuyến (trung vị, bước) |", "|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            t = res[n]["test"][pt]
            L.append(f"| {n} | {cell(t, 'recall')} | {cell(t, 'precision')} | {cell(t, 'fa')} | "
                     + " | ".join(cell(t, f'delay_p{q}', 1) for q in PCT) + f" | {cell(t, 'offline_start_median', 1)} |")
        for n in names[1:]:
            a, b = res[ref]["blocks"][pt], res[n]["blocks"][pt]
            L.append(f"| *{ref} − {n}* | {paired(a, b, 'recall')} | {paired(a, b, 'precision')} | "
                     f"{paired(a, b, 'fa', True)} | — | {paired(a, b, 'delay_p50', True, 1)} | — | "
                     f"{paired(a, b, 'delay_p90', True, 1)} | — |")
    for pt, title in (("default", "điểm mặc định"), ("recall_target", "θ chọn cho recall 0,80")):
        L += [f"\n## 7.3 Theo nguyên nhân — {title}\n",
              "| Mô hình | Nguyên nhân | Recall ↑ | Precision ↑ | Cảnh báo giả / nút–ngày ↓ | Trễ P25 | P50 | P75 | P90 | "
              "Đầu đợt ngoại tuyến (P50) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in C.CAUSES:
            for n in names:
                t = res[n]["test"][pt]
                cc = f"**{c}**" if c == "link_degradation" else c
                L.append(f"| {n} | {cc} | {cell(t, f'recall_{c}')} | {cell(t, f'precision_{c}')} | {cell(t, f'fa_{c}')} | "
                         + " | ".join(cell(t, f'delay_p{q}_{c}', 1) for q in PCT)
                         + f" | {cell(t, f'offline_start_median_{c}', 1)} |")
    L += ["\n## 8.1 Tiên lượng tại cùng đợt, cùng mốc (cảnh báo muộn hơn của hai mô hình + k), hỗn hợp nguyên nhân\n",
          "Đủ điều kiện = đợt tham chiếu được CẢ HAI mô hình ghép (điểm mặc định) và còn mở tại mốc; tỉ lệ tính trên số "
          "đợt tham chiếu. 'Riêng' = tỉ lệ đủ điều kiện nếu mỗi mô hình dùng mốc của chính nó (cách của Bảng 11).\n",
          "| So sánh | k | Đủ điều kiện (chung) | Riêng CERES / riêng đối chứng | C-index CERES | C-index đối chứng | "
          "Δ C-index | IBS CERES | IBS đối chứng | Δ IBS | MAE CERES | MAE đối chứng | Δ MAE |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for other, cm in common.items():
        t, rows = cm["test"], cm["blocks"]
        for k in OFFSETS:
            L.append(f"| CERES vs {other} | {k} | {cell(t, f'elig@{k}')} | {cell(t, f'elig_own_a@{k}')} / "
                     f"{cell(t, f'elig_own_b@{k}')} | {cell(t, f'c_index_a@{k}')} | {cell(t, f'c_index_b@{k}')} | "
                     f"{paired([{'x': r.get(f'c_index_a@{k}')} for r in rows], [{'x': r.get(f'c_index_b@{k}')} for r in rows], 'x')} | "
                     f"{cell(t, f'ibs_a@{k}', 4)} | {cell(t, f'ibs_b@{k}', 4)} | "
                     f"{paired([{'x': r.get(f'ibs_a@{k}')} for r in rows], [{'x': r.get(f'ibs_b@{k}')} for r in rows], 'x', True, 4)} | "
                     f"{cell(t, f'mae_median_a@{k}', 2)} | {cell(t, f'mae_median_b@{k}', 2)} | "
                     f"{paired([{'x': r.get(f'mae_median_a@{k}')} for r in rows], [{'x': r.get(f'mae_median_b@{k}')} for r in rows], 'x', True, 2)} |")
    L += ["\n## 8.2 T3 trên mọi nút–bước bất thường thật: tính theo bước (như Bảng 9) và tính đều theo đợt\n",
          "| Mô hình | Head | C-index theo bước | C-index đều theo đợt | IBS theo bước | IBS đều theo đợt | MAE theo bước | "
          "MAE đều theo đợt |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        t = res[n]["t3"]
        for tag, h in (("true", "nguyên nhân thật"), ("mix", "hỗn hợp nguyên nhân")):
            L.append(f"| {n} | {h} | {cell(t, f'c_index_{tag}_step')} | {cell(t, f'c_index_{tag}_ep')} | "
                     f"{cell(t, f'ibs_{tag}_step', 4)} | {cell(t, f'ibs_{tag}_ep', 4)} | {cell(t, f'mae_median_{tag}_step', 2)} | "
                     f"{cell(t, f'mae_median_{tag}_ep', 2)} |")
    for n in names[1:]:
        a, b = res[ref]["t3_blocks"], res[n]["t3_blocks"]
        for tag in ("true", "mix"):
            L.append(f"| *CERES − {n}* | {tag} | {paired(a, b, f'c_index_{tag}_step')} | {paired(a, b, f'c_index_{tag}_ep')} | "
                     f"{paired(a, b, f'ibs_{tag}_step', True, 4)} | {paired(a, b, f'ibs_{tag}_ep', True, 4)} | "
                     f"{paired(a, b, f'mae_median_{tag}_step', True, 2)} | {paired(a, b, f'mae_median_{tag}_ep', True, 2)} |")
    (R / "OPERATING.md").write_text("\n".join(L) + "\n")
    print("→ results/OPERATING.md")


if __name__ == "__main__":
    main()
