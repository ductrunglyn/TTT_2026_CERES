"""TN5 (phản biện Ý 5): đánh giá trên toàn luồng test, như khi vận hành — không dùng nhãn thật để chọn bước chấm.

1. Giải mã nhân quả: một đợt dự đoán (nút n, nguyên nhân c) là đoạn của bộ giải mã đợt (nối khe ≤ G_c, bỏ đoạn
   ngắn hơn M_c; G, M chọn trên val như T2). Cảnh báo MỞ tại bước τ đầu tiên ≥ t0 + M_c − 1 mà nhãn dự đoán tại τ là c:
   khi đó, chỉ dựa trên các bước ≤ τ, đoạn đã chắc chắn dài ≥ M_c. (Điểm đầu t0 được ghi lùi — đã biết ở τ.)
2. Ghép với đợt tham chiếu: cùng nút, cùng nguyên nhân, IoU ≥ 0,5, một–một (như T2); bản không đòi cùng nguyên nhân
   để đo sai nguyên nhân.
3. Mức luồng: độ trễ phát hiện = τ − khởi phát thật (bước; trung vị, phân vị 25/75/90), tỉ lệ bỏ sót = 1 − recall
   mức đợt (gộp mọi nguyên nhân), cảnh báo giả = đợt dự đoán không ghép được / nút–ngày.
4. Tiên lượng tại τ + k (k = 0, 5, 10, 20), chỉ trên đợt ghép được còn mở theo nhãn: hỗn hợp nguyên nhân dự đoán
   S(h) = Σ_c p(c | bất thường) S_c(h) — không dùng head nguyên nhân thật. Kaplan–Meier theo nguyên nhân của đợt dự
   đoán, tuổi = số bước tính từ điểm đầu đợt DỰ ĐOÁN (không dùng tuổi thật).
Mỗi chỉ số tính trên từng đoạn trong 10 đoạn test, báo trung bình ± độ lệch chuẩn (ddof = 1).

    python stream_eval.py
Ra results/STREAM_T5.json và results/STREAM_T5.md.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from configs import config as C
from data.dataset import Normalizer, WindowData
from decode.episodes import clip_gt, decode
from evaluation.metrics import KaplanMeierByCause, survival
from evaluation.runner import predict_part
from models.losses import survival_curve
from predict import load_model, norm_source
from report import Truth, part_steps, runs_of_steps, test_blocks

MODELS = [("CERES", "reg_r1_wd"), ("Graph WaveNet", "base_gwnet_r1"), ("STGCN", "base_stgcn_r1"),
          ("MS-TCN", "base_mstcn_r1")]
OFFSETS = (0, 5, 10, 20)
IOU = 0.5
R = C.RESULTS_DIR


def pairs(pred: pd.DataFrame, gt: pd.DataFrame, same_cause: bool = True) -> list[tuple[int, int]]:
    """Ghép một–một tham lam theo IoU giảm dần (cùng nút; cùng nguyên nhân nếu same_cause). Trả (chỉ số pred, chỉ số gt)."""
    out = []
    keys = ["node_id", "cause"] if same_cause else ["node_id"]
    for key, gp in pred.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        gg = gt[np.logical_and.reduce([gt[k] == v for k, v in zip(keys, key)])]
        if gg.empty:
            continue
        ps, pe = gp.t0.to_numpy()[:, None], gp.t1.to_numpy()[:, None]
        gs, ge = gg.t0.to_numpy()[None], gg.t1.to_numpy()[None]
        inter = np.clip(np.minimum(pe, ge) - np.maximum(ps, gs) + 1, 0, None)
        iou = inter / (np.maximum(pe, ge) - np.minimum(ps, gs) + 1)
        used_p, used_g = set(), set()
        for i, j in sorted(zip(*np.nonzero(iou >= IOU)), key=lambda ij: -iou[ij]):
            if i in used_p or j in used_g:
                continue
            used_p.add(i), used_g.add(j)
            out.append((int(gp.index[i]), int(gg.index[j])))
    return out


def alert_time(lab: np.ndarray, s: int, ep: pd.DataFrame, min_len: dict) -> np.ndarray:
    """lab (L, N) nhãn dự đoán của dải bắt đầu ở bước s. Bước mở cảnh báo của từng đợt dự đoán."""
    out = np.empty(len(ep), np.int64)
    for i, (n, c, t0, t1) in enumerate(zip(ep.node_id.to_numpy() - 1, ep.cause, ep.t0, ep.t1)):
        ci = C.CLASSES.index(c)
        a = t0 + min_len[c] - 1
        hit = np.flatnonzero(lab[a - s:t1 - s + 1, n] == ci)
        out[i] = a + hit[0]
    return out


def mixture_surv(prob: np.ndarray, hazard: np.ndarray) -> np.ndarray:
    """prob (M, 6), hazard (M, 5, K) → S(h) (M, K) trộn theo p(c | bất thường)."""
    p = prob[:, 1:] / np.clip(prob[:, 1:].sum(1, keepdims=True), 1e-12, None)
    s = survival_curve(torch.as_tensor(hazard.astype(np.float32))).numpy()
    return (p[:, :, None] * s).sum(1)


def summarize(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])], float)
        if len(v):
            out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v)))
    return out


def main() -> None:
    trA, trB = Truth("A"), Truth("B")
    tr_steps = part_steps(trA, "train")
    eps = trA.episodes[np.isin(trA.episodes.t0, tr_steps) & np.isin(trA.episodes.t1, tr_steps) & ~trA.episodes.censored]
    km = KaplanMeierByCause({c: (g.t1 - g.t0 + 1).to_numpy() for c, g in eps.groupby("cause")})
    te = part_steps(trB, "test")
    blocks = test_blocks(te)
    res = {}
    for label, name in MODELS:
        dec = json.loads((R / name / "report.json").read_text())["decoder"]
        model, cfg = load_model(name, "cuda")
        ns = norm_source(cfg, name)
        data = WindowData("B", model.receptive_field, C.OUT_STEPS, "cuda", Normalizer(ns["norm_net"]),
                          Normalizer(ns["norm_env"]))
        pr = predict_part(model, data, "test", keep_hazard=True)
        t_idx, prob, haz = pr["t"], pr["prob"], pr["hazard"]
        lab_all = prob.argmax(-1)
        del model
        torch.cuda.empty_cache()
        rows, rows_km, counts = [], [], dict(n_gt=0, n_pred=0, n_match=0, n_points={k: 0 for k in OFFSETS})
        for b in blocks:
            row, row_km = {}, {}
            spans = runs_of_steps(b)
            gt = clip_gt(trB.episodes, spans).reset_index(drop=True)
            pe = []
            for s, e in spans:
                lab = lab_all[np.searchsorted(t_idx, s):np.searchsorted(t_idx, e)]
                d = decode(lab, t_offset=s, gap=dec["gap"], min_len=dec["min_len"])
                d["alert"] = alert_time(lab, s, d, dec["min_len"]) if len(d) else []
                pe.append(d)
            pred = pd.concat(pe, ignore_index=True)
            mp = pairs(pred, gt, True)
            ma = pairs(pred, gt, False)
            n_days = len(b) * C.N_NODES / 288
            row["recall"] = len(mp) / max(len(gt), 1)
            row["precision"] = len(mp) / max(len(pred), 1)
            row["miss_rate"] = 1 - row["recall"]
            row["false_alarms_per_node_day"] = (len(pred) - len(mp)) / n_days
            row["recall_any_cause"] = len(ma) / max(len(gt), 1)
            row["wrong_cause_frac"] = (float(np.mean([pred.cause[i] != gt.cause[j] for i, j in ma]))
                                       if ma else None)
            if mp:
                pi, gi = map(np.asarray, zip(*mp))
                delay = pred.alert.to_numpy()[pi] - gt.t0.to_numpy()[gi]
                row.update(delay_median=float(np.median(delay)), delay_p25=float(np.percentile(delay, 25)),
                           delay_p75=float(np.percentile(delay, 75)), delay_p90=float(np.percentile(delay, 90)),
                           alert_before_end_frac=float(np.mean(pred.alert.to_numpy()[pi] <= gt.t1.to_numpy()[gi])))
                for c in C.CAUSES:
                    m = pred.cause.to_numpy()[pi] == c
                    if m.any():
                        row[f"delay_median_{c}"] = float(np.median(delay[m]))
                counts["n_match"] += len(mp)
                # tiên lượng tại τ + k trên đợt ghép được còn mở
                if haz is not None:
                    for k in OFFSETS:
                        st = pred.alert.to_numpy()[pi] + k
                        nd = pred.node_id.to_numpy()[pi] - 1
                        open_ = (st <= gt.t1.to_numpy()[gi]) & (st <= b[-1])
                        st, nd = st[open_], nd[open_]
                        if len(st) < 20:
                            continue
                        pos = np.searchsorted(t_idx, st)
                        surv = mixture_surv(prob[pos, nd].astype(np.float32), haz[pos, nd])
                        t_rem, cens = trB.t_rem[st, nd].astype(np.int64), trB.cens[st, nd]
                        sv = survival(surv, t_rem, cens)
                        row.update({f"{m}@{k}": sv[m] for m in ("c_index", "ibs", "mae_median")})
                        counts["n_points"][k] += len(st)
                        if label == "CERES":                          # Kaplan–Meier: tuổi từ điểm đầu đợt dự đoán
                            age = st - pred.t0.to_numpy()[pi][open_] + 1
                            cause = np.array([C.CAUSES.index(c) for c in pred.cause.to_numpy()[pi][open_]])
                            skm = survival(km(cause, age), t_rem, cens)
                            row_km.update({f"{m}@{k}": skm[m] for m in ("c_index", "ibs", "mae_median")})
            counts["n_gt"] += len(gt)
            counts["n_pred"] += len(pred)
            rows.append(row)
            rows_km.append(row_km)
        res[label] = dict(run=name, decoder=dec, test=summarize(rows), counts=counts, blocks=rows)
        if label == "CERES":
            res["Kaplan–Meier (tuổi từ đầu đợt dự đoán)"] = dict(test=summarize(rows_km))
        t = res[label]["test"]
        print(label, {k: round(t[k]["mean"], 4) for k in ("recall", "precision", "false_alarms_per_node_day",
                                                          "delay_median", "c_index@0") if k in t}, counts, flush=True)
    (R / "STREAM_T5.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    write_md(res)
    (R / "STREAM_T5.md").write_text((R / "STREAM_T5.md").read_text() + paired_md(res))


def write_md(res: dict) -> None:
    def cell(d, k, f="{:.3f}"):
        v = d.get(k)
        return "—" if v is None else (f.format(v["mean"]) + " ± " + f.format(v["std"]))

    md = ["# TN5 — đánh giá theo luồng trên test (khối B, 10 đoạn; trung bình ± độ lệch chuẩn)\n",
          "Cảnh báo mở khi đoạn dự đoán đã dài đủ M_c bước (chỉ dùng bước ≤ t). Ghép: cùng nút, cùng nguyên nhân, "
          "IoU ≥ 0,5. Độ trễ = bước mở cảnh báo − khởi phát thật (bước 5 phút).\n",
          "## Phát hiện (T1/T2 mức luồng)\n",
          "| Mô hình | Recall đợt ↑ | Precision đợt ↑ | Bỏ sót ↓ | Cảnh báo giả / nút–ngày ↓ | Trễ trung vị ↓ | Trễ P25 | Trễ P75 | Trễ P90 "
          "| Recall bất kể nguyên nhân | Tỉ lệ sai nguyên nhân | Số đợt thật / dự đoán / ghép |\n|---|" + "---|" * 11]
    for label, r in res.items():
        if "counts" not in r:
            continue
        t, c = r["test"], r["counts"]
        md.append(f"| {label} | " + " | ".join([cell(t, "recall"), cell(t, "precision"), cell(t, "miss_rate"),
                                                 cell(t, "false_alarms_per_node_day"), cell(t, "delay_median", "{:.1f}"),
                                                 cell(t, "delay_p25", "{:.1f}"), cell(t, "delay_p75", "{:.1f}"),
                                                 cell(t, "delay_p90", "{:.1f}"), cell(t, "recall_any_cause"),
                                                 cell(t, "wrong_cause_frac")])
                  + f" | {c['n_gt']} / {c['n_pred']} / {c['n_match']} |")
    md += ["\n**Trễ trung vị theo nguyên nhân (bước):**\n",
           "| Mô hình | " + " | ".join(C.CAUSES) + " |\n|---|" + "---|" * len(C.CAUSES)]
    for label, r in res.items():
        if "counts" in r:
            md.append(f"| {label} | " + " | ".join(cell(r["test"], f"delay_median_{c}", "{:.1f}") for c in C.CAUSES) + " |")
    md += ["\n## Tiên lượng (T3) tại lúc cảnh báo + k bước, hỗn hợp nguyên nhân dự đoán, chỉ đợt ghép được còn mở\n",
           "| Mô hình | k | C-index ↑ | IBS ↓ | MAE trung vị (bước) ↓ | Số điểm (gộp 10 đoạn) |\n|---|---|---|---|---|---|"]
    for label, r in res.items():
        for k in OFFSETS:
            if f"c_index@{k}" not in r["test"]:
                continue
            n = r.get("counts", {}).get("n_points", {}).get(k, res["CERES"]["counts"]["n_points"][k])
            md.append(f"| {label} | {k} | {cell(r['test'], f'c_index@{k}')} | {cell(r['test'], f'ibs@{k}', '{:.4f}')} | "
                      f"{cell(r['test'], f'mae_median@{k}', '{:.2f}')} | {n} |")
    (R / "STREAM_T5.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()


def paired_md(res: dict, a: str = "CERES", b: str = "Graph WaveNet") -> str:
    """Hiệu theo cặp trên cùng đoạn test (a − b): trung bình ± độ lệch chuẩn, (số đoạn a tốt hơn)."""
    lower = ("miss_rate", "false_alarms_per_node_day", "delay_median", "ibs", "mae_median")
    keys = ["recall", "precision", "false_alarms_per_node_day", "delay_median"] + \
           [f"{m}@{k}" for k in OFFSETS for m in ("c_index", "ibs", "mae_median")]
    md = [f"\n## Hiệu theo cặp {a} − {b} trên cùng đoạn\n", "| Chỉ số | Hiệu | Số đoạn " + a + " tốt hơn |\n|---|---|---|"]
    for k in keys:
        d = np.array([ra.get(k, np.nan) - rb.get(k, np.nan) for ra, rb in zip(res[a]["blocks"], res[b]["blocks"])], float)
        d = d[np.isfinite(d)]
        if len(d) < 2:
            continue
        better = (d < 0) if k.split("@")[0] in lower else (d > 0)
        md.append(f"| {k} | {d.mean():+.4f} ± {d.std(ddof=1):.4f} | {int(better.sum())}/{len(d)} (hoà {int((d == 0).sum())}) |")
    return "\n".join(md) + "\n"
