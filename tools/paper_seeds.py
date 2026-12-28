"""Đánh giá theo luồng và T3 cho từng seed huấn luyện (bảng tab:stream, tab:streamt3, tab:t3 và nhận xét 8 của bài).

Với mỗi seed s (42 = lượt gốc, 43–46 = hậu tố _s<seed>), suy luận MỘT lần trên test khối B cho CERES, Graph WaveNet,
STGCN, MS-TCN rồi tính, cùng logic với stream_eval.py và operating_eval.py:
  * luồng (điểm mặc định = argmax, bộ giải mã đợt chọn trên val): recall, precision, cảnh báo giả / nút–ngày, độ trễ
    trung vị và phân vị 90, tỉ lệ sai nguyên nhân; tiên lượng tại cảnh báo + k (hỗn hợp nguyên nhân); Kaplan–Meier với
    tuổi tính từ đầu đợt dự đoán của CERES;
  * T3 trên mọi nút–bước bất thường thật: head nguyên nhân thật và hỗn hợp nguyên nhân, tính theo bước và đều theo đợt;
  * nhận xét 8: CERES và Graph WaveNet trên cùng đợt, cùng mốc (cảnh báo muộn hơn + k).
Kết quả mỗi seed: results/paper_seeds/seed_<s>.json (bỏ qua seed đã có, trừ khi --force).

    python tools/paper_seeds.py [--seeds 42 43 ...] [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from decode.episodes import clip_gt
from evaluation.metrics import KaplanMeierByCause, survival
from operating_eval import episode_index, episode_weighted, infer, stream, true_cause_surv
from report import Truth, part_steps, runs_of_steps, test_blocks
from stream_eval import OFFSETS, mixture_surv, pairs

R = C.RESULTS_DIR
OUT = R / "paper_seeds"
MODELS = [("CERES", "reg_r1_wd"), ("Graph WaveNet", "base_gwnet_r1"), ("STGCN", "base_stgcn_r1"),
          ("MS-TCN", "base_mstcn_r1")]


def run_name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_s{seed}"


def stream_rows(it, dec, trB, blocks, gts, km=None):
    lab_all = it["prob"].astype(np.float32).argmax(-1)
    haz = it["hazard"]
    rows, rows_km, streams = [], [], []
    for b, gt in zip(blocks, gts):
        row, row_km = {}, {}
        pred = stream(b, it, lab_all, dec)
        mp, ma = pairs(pred, gt, True), pairs(pred, gt, False)
        streams.append((pred, mp))
        n_days = len(b) * C.N_NODES / 288
        row.update(recall=len(mp) / max(len(gt), 1), precision=len(mp) / max(len(pred), 1),
                   false_alarms_per_node_day=(len(pred) - len(mp)) / n_days,
                   wrong_cause_frac=float(np.mean([pred.cause[i] != gt.cause[j] for i, j in ma])) if ma else None,
                   n_gt=len(gt), n_pred=len(pred), n_match=len(mp))
        if mp:
            pi, gi = map(np.asarray, zip(*mp))
            delay = pred.alert.to_numpy()[pi] - gt.t0.to_numpy()[gi]
            row.update(delay_median=float(np.median(delay)), delay_p90=float(np.percentile(delay, 90)))
            if haz is not None:
                for k in OFFSETS:
                    st = pred.alert.to_numpy()[pi] + k
                    nd = pred.node_id.to_numpy()[pi] - 1
                    open_ = (st <= gt.t1.to_numpy()[gi]) & (st <= b[-1])
                    st, nd = st[open_], nd[open_]
                    if len(st) < 20:
                        continue
                    pos = np.searchsorted(it["t"], st)
                    t_rem, cens = trB.t_rem[st, nd].astype(np.int64), trB.cens[st, nd]
                    sv = survival(mixture_surv(it["prob"][pos, nd].astype(np.float32), haz[pos, nd]), t_rem, cens)
                    row.update({f"{m}@{k}": sv[m] for m in ("c_index", "ibs", "mae_median")})
                    row[f"n_points@{k}"] = int(len(st))
                    if km is not None:
                        age = st - pred.t0.to_numpy()[pi][open_] + 1
                        cause = np.array([C.CAUSES.index(c) for c in pred.cause.to_numpy()[pi][open_]])
                        skm = survival(km(cause, age), t_rem, cens)
                        row_km.update({f"{m}@{k}": skm[m] for m in ("c_index", "ibs", "mae_median")})
        rows.append(row)
        rows_km.append(row_km)
    return rows, rows_km, streams


def t3_rows(it, trB, blocks, eid_all):
    rng = np.random.default_rng(C.SEED)
    out = []
    for b in blocks:
        y = trB.y[b]
        ti, ni = np.nonzero(y > 0)
        st = b[ti]
        pos = np.searchsorted(it["t"], st)
        haz, prob = it["hazard"][pos, ni], it["prob"][pos, ni].astype(np.float32)
        t_rem, cens, eid = trB.t_rem[st, ni].astype(np.int64), trB.cens[st, ni], eid_all[st, ni]
        row = {}
        for tag, sv in (("true", true_cause_surv(haz, y[ti, ni])), ("mix", mixture_surv(prob, haz))):
            s_step, s_ep = survival(sv, t_rem, cens), episode_weighted(sv, t_rem, cens, eid, rng)
            row.update({f"{m}_{tag}_step": s_step[m] for m in ("c_index", "ibs", "mae_median")})
            row.update({f"{m}_{tag}_ep": s_ep[m] for m in ("c_index", "ibs", "mae_median")})
        out.append(row)
    return out


def common_rows(sa, sb, ia, ib, blocks, gts, trB):
    rows = []
    for bi, (b, gt) in enumerate(zip(blocks, gts)):
        (pa, ma), (pb, mb) = sa[bi], sb[bi]
        al_a = {g: pa.alert.iat[p] for p, g in ma}
        al_b = {g: pb.alert.iat[p] for p, g in mb}
        both = sorted(set(al_a) & set(al_b))
        row = dict(n_gt=len(gt), n_both=len(both))
        for k in OFFSETS:
            g = np.array(both, int)
            anchor = np.array([max(al_a[x], al_b[x]) for x in both], int) + k
            ok = (anchor <= gt.t1.to_numpy()[g]) & (anchor <= b[-1]) if len(g) else np.zeros(0, bool)
            g, anchor = g[ok], anchor[ok]
            row[f"elig@{k}"] = len(g) / max(len(gt), 1)
            if len(g) < 20:
                continue
            nd = gt.node_id.to_numpy()[g] - 1
            t_rem, cens = trB.t_rem[anchor, nd].astype(np.int64), trB.cens[anchor, nd]
            for tag, it in (("a", ia), ("b", ib)):
                pos = np.searchsorted(it["t"], anchor)
                sv = survival(mixture_surv(it["prob"][pos, nd].astype(np.float32), it["hazard"][pos, nd]), t_rem, cens)
                row.update({f"{m}_{tag}@{k}": sv[m] for m in ("c_index", "ibs", "mae_median")})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    trA, trB = Truth("A"), Truth("B")
    tr_steps = part_steps(trA, "train")
    eps = trA.episodes[np.isin(trA.episodes.t0, tr_steps) & np.isin(trA.episodes.t1, tr_steps) & ~trA.episodes.censored]
    km = KaplanMeierByCause({c: (g.t1 - g.t0 + 1).to_numpy() for c, g in eps.groupby("cause")})
    blocks = test_blocks(part_steps(trB, "test"))
    gts = [clip_gt(trB.episodes, runs_of_steps(b)).reset_index(drop=True) for b in blocks]
    eid_all = episode_index(trB)
    for s in args.seeds:
        f = OUT / f"seed_{s}.json"
        if f.exists() and not args.force:
            continue
        names = {lab: run_name(base, s) for lab, base in MODELS}
        if not all((R / n / "report.json").exists() for n in names.values()):
            print(f"seed {s}: thiếu lượt, bỏ qua", flush=True)
            continue
        res, infs, strs = {}, {}, {}
        for lab, n in names.items():
            dec = json.loads((R / n / "report.json").read_text())["decoder"]
            it = infer(n, "B", "test", hazard=True)
            rows, rows_km, streams = stream_rows(it, dec, trB, blocks, gts, km if lab == "CERES" else None)
            res[lab] = dict(run=n, stream=rows)
            if lab == "CERES":
                res["Kaplan–Meier"] = dict(stream=rows_km)
            if it["hazard"] is not None:
                res[lab]["t3"] = t3_rows(it, trB, blocks, eid_all)
            if lab in ("CERES", "Graph WaveNet"):
                infs[lab], strs[lab] = it, streams
            else:
                del it
            torch.cuda.empty_cache()
            print(s, lab, {k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 4)
                           for k in ("recall", "precision", "false_alarms_per_node_day")}, flush=True)
        res["common"] = common_rows(strs["CERES"], strs["Graph WaveNet"], infs["CERES"], infs["Graph WaveNet"],
                                    blocks, gts, trB)
        f.write_text(json.dumps(res, default=float))
        del infs, strs
        print(f"→ {f}", flush=True)


if __name__ == "__main__":
    main()
