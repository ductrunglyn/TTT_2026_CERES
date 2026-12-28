"""Đặc trưng khối B2 mới / B3 (topo khác) so với A (train) và B gốc: tỉ lệ lớp, độ dài đợt, xu hướng theo nút,
độ sâu cây định tuyến, môi trường. Ghi results_B2moi/DAC_TRUNG_B2MOI.txt, hoặc results_B3/DAC_TRUNG_B3.txt (--khoi B3,
có cả cột B2moi để so).

    python tools/b2/dac_trung_b2moi.py
    python tools/b2/dac_trung_b2moi.py --khoi B3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
CACHE = {"A": ROOT / "cache" / "A", "B": ROOT / "cache" / "B", "B2moi": ROOT / "cache_B2moi" / "B"}
NEW = ["B2moi"]
CAUSES = ("congestion_burst", "interference", "link_degradation", "node_failure", "battery_drain")
OUT = ROOT / "results_B2moi" / "DAC_TRUNG_B2MOI.txt"


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--khoi", choices=["B2", "B3"], default="B2")
    if ap.parse_args().khoi == "B3":
        CACHE["B3"] = ROOT / "cache_B3" / "B"
        NEW.append("B3")
        OUT = ROOT / "results_B3" / "DAC_TRUNG_B3.txt"
    ep = {k: pd.read_parquet(d / "episodes.parquet") for k, d in CACHE.items()}
    meta = {k: json.loads((d / "meta.json").read_text()) for k, d in CACHE.items()}
    L = []
    L.append("1. Số đợt và tỉ lệ ô theo lớp (trên toàn khối)")
    for k in CACHE:
        cc = meta[k]["class_counts"]
        tot = sum(cc.values())
        L.append(f"  {k:6s} đợt {len(ep[k]):6d}  " + "  ".join(f"{c[:4]} {cc[c] / tot:.3f}" for c in cc))
    L.append("\n2. Độ dài đợt (bước): trung vị / p90 / tỉ lệ > 72 / KS D so với A")
    dur = {k: (e.t1 - e.t0 + 1).to_numpy() for k, e in ep.items()}
    for k in CACHE:
        D = stats.ks_2samp(dur["A"], dur[k]).statistic
        L.append(f"  {k:6s} {np.median(dur[k]):5.0f} / {np.percentile(dur[k], 90):5.0f} / {(dur[k] > 72).mean():.3f}"
                 f" / D={D:.3f}")
    L.append(f"  theo nguyên nhân (trung vị {' / '.join(CACHE)}):")
    for c in CAUSES:
        L.append(f"    {c:18s} " + " / ".join(
            f"{np.median((e.t1 - e.t0 + 1)[e.cause == c]):.0f}" for e in ep.values()))
    L.append("\n3. Xu hướng theo nút: Spearman tần suất đợt theo nút (40 nút)")
    pairs = [("A", "B")] + [(a, k) for k in NEW for a in ("A", "B")] + ([("B2moi", "B3")] if "B3" in NEW else [])
    L.append(f"  {'nguyên nhân':18s} " + "  ".join(f"{a}~{b}" for a, b in pairs))
    cnt = {k: e.groupby(["cause", "node_id"]).size().unstack(fill_value=0).reindex(columns=range(1, 41),
                                                                                    fill_value=0) for k, e in ep.items()}
    for c in CAUSES:
        v = {k: cnt[k].loc[c].to_numpy() if c in cnt[k].index else np.zeros(40) for k in CACHE}
        r = [stats.spearmanr(v[a], v[b]).statistic for a, b in pairs]
        L.append(f"  {c:18s} " + "  ".join(f"{x:+.3f}" for x in r))
    L.append("\n4. Cây định tuyến: số bước nhảy tới sink (hop_count_to_sink, bước có tuyến)")
    hop_i = meta["A"]["net_columns"].index("hop_count_to_sink")
    for k, d in CACHE.items():
        x = np.load(d / "x_net.npy", mmap_mode="r")[::12, :, hop_i]
        x = x[np.isfinite(x) & (x > 0)]
        L.append(f"  {k:6s} trung bình {x.mean():.2f}  tối đa {x.max():.0f}  " +
                 " ".join(f"{h}:{(x == h).mean():.2f}" for h in range(1, int(x.max()) + 1)))
    eB = np.load(CACHE["B"] / "x_env.npy", mmap_mode="r")[::50, :, :7]
    ma = pd.read_csv(ROOT / "cache" / "A" / "node_metadata.csv")
    a = ma[ma.node_id >= 1].sort_values("node_id")
    for k in NEW:
        L.append(f"\n5. Môi trường: x_env {k} so với B (cùng khoảng thời gian)")
        eM = np.load(CACHE[k] / "x_env.npy", mmap_mode="r")[::50, :, :7]
        same = np.isclose(eB, eM, equal_nan=True).all(axis=(0, 2))
        L.append(f"  nút có môi trường giống hệt nút cùng số hiệu ở B: {int(same.sum())}/40")
        perm = []
        for n in range(40):
            hit = [m for m in range(40) if np.isclose(eM[:, n], eB[:, m], equal_nan=True).all()]
            perm.append(hit[0] + 1 if hit else -1)
        L.append(f"  nút {k} lấy môi trường của nút B: {perm}")
        md = pd.read_csv(CACHE[k] / "node_metadata.csv")
        s = md[md.node_id >= 1].sort_values("node_id")
        dxy = np.hypot(s.x_m.to_numpy() - a.x_m.to_numpy(), s.y_m.to_numpy() - a.y_m.to_numpy())
        L.append(f"6. Toạ độ {k}: nút dịch chuyển so với A — trung vị {np.median(dxy):.1f} m, tối đa {dxy.max():.1f} m; "
                 f"vùng (zone_id) trùng {(s.zone_id.to_numpy() == a.zone_id.to_numpy()).mean():.2f}")
    txt = "\n".join(L)
    OUT.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
