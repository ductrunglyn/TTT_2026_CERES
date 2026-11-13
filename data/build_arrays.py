"""Data_v2 CSV → mảng lưới (bước × nút) trong cache/<khối>/. Chạy một lần mỗi khi dữ liệu đổi.

    python data/build_arrays.py            # cả hai khối
    python data/build_arrays.py --block A

Kết quả mỗi khối (T = số bước, N = 40, chỉ số nút = node_id − 1):
    x_net.npy   (T, N, F)  float32, còn NaN — chuẩn hoá ở data/dataset.py bằng thống kê train
    x_env.npy   (T, N, E)  float32, còn NaN
    parent.npy  (T, N)     int16: −1 không có tuyến, 0 sink, 1..40 node_id của nút cha
    y.npy       (T, N)     int8: chỉ số trong CLASSES, IGNORE (−1) nếu bị che
    t_rem.npy   (T, N)     int16: thời gian còn lại của đợt chứa (t, n), 0 nếu bình thường
    age.npy     (T, N)     int16: tuổi đợt tại t (1 ở bước đầu) — chỉ cho baseline KM, không vào mô hình
    censored.npy(T, N)     bool: đợt chưa kết thúc ở cuối khối
    interval.npy(T,)       int64
    episodes.parquet       một dòng mỗi đợt: node_id, cause, t0, t1 (chỉ số bước), censored, event_id, schedule
    meta.json              thứ tự cột, kích thước, nguồn
    node_metadata.csv      bản chép toạ độ nút (để chạy mô hình mà không cần dữ liệu gốc)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pcsv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

LABEL_COLS = ["interval_id", "node_id", "anomaly_label", "primary_scenario_event_id", "label_suppression_reason"]


def read(block_dir: Path, table: str, cols: list[str]) -> pd.DataFrame:
    opts = pcsv.ConvertOptions(include_columns=cols, strings_can_be_null=True)
    return pcsv.read_csv(block_dir / f"{table}.csv", convert_options=opts).to_pandas()


def to_grid(df: pd.DataFrame, cols, t0: int, T: int, dtype=np.float32, fill=np.nan) -> np.ndarray:
    out = np.full((T, C.N_NODES, len(cols)), fill, dtype=dtype)
    ti = df["interval_id"].to_numpy() - t0
    ni = df["node_id"].to_numpy() - 1
    out[ti, ni] = df[list(cols)].to_numpy(dtype=dtype)
    return out


def build(block: str) -> None:
    src = C.DATA_DIR / C.BLOCKS[block]
    dst = C.CACHE_DIR / block
    dst.mkdir(parents=True, exist_ok=True)
    tic = time.time()

    # ------------------------------------------------ routing: lưới thời gian, cây định tuyến, nhãn CB/INT/LD/NF
    r = read(src, "routing_timeseries", ["timestamp", "parent_id"] + list(C.VIEWS["routing"]) + LABEL_COLS)
    r = r[r.node_id.between(1, C.N_NODES)]
    t0, t1 = int(r.interval_id.min()), int(r.interval_id.max())
    T = t1 - t0 + 1
    assert r.interval_id.nunique() == T, "lưới interval phải liền"
    assert len(r) == T * C.N_NODES and not r.duplicated(["interval_id", "node_id"]).any()
    stamps = r[["interval_id", "timestamp"]].drop_duplicates().set_index("timestamp").interval_id

    x_routing = to_grid(r, C.VIEWS["routing"], t0, T)
    parent = to_grid(r.assign(parent_id=r.parent_id.fillna(-1)), ["parent_id"], t0, T, np.int16, -1)[..., 0]

    # ------------------------------------------------ link: liên kết lên nút cha (≈ 1 dòng / nút–bước)
    lk_cols = [c for c in C.VIEWS["link"] if c not in ("link_present", "one_hop_delay_missing")]
    lk = read(src, "link_quality", ["interval_id", "node_id", "is_current_parent_link"] + lk_cols)
    lk = lk[(lk.is_current_parent_link == 1) & lk.node_id.between(1, C.N_NODES)]
    lk = lk.drop_duplicates(["interval_id", "node_id"])
    lk["link_present"] = 1.0
    lk["one_hop_delay_missing"] = lk.one_hop_delay_ms.isna().astype(np.float32)
    x_link = to_grid(lk, C.VIEWS["link"], t0, T)
    x_link[..., C.VIEWS["link"].index("link_present")] = np.nan_to_num(x_link[..., C.VIEWS["link"].index("link_present")])

    # ------------------------------------------------ traffic
    tr_cols = [c for c in C.VIEWS["traffic"] if c != "sample_age_missing"]
    tr = read(src, "traffic_congestion", ["interval_id", "node_id"] + tr_cols)
    tr["sample_age_missing"] = tr.mean_sample_age_at_delivery_s.isna().astype(np.float32)
    x_traffic = to_grid(tr, C.VIEWS["traffic"], t0, T)

    # ------------------------------------------------ energy (+ nhãn BD)
    en = read(src, "energy", list(C.VIEWS["energy"]) + LABEL_COLS)
    x_energy = to_grid(en, C.VIEWS["energy"], t0, T)

    x_net = np.concatenate([x_routing, x_link, x_traffic, x_energy], axis=-1)

    # ------------------------------------------------ môi trường (biến ngoại sinh) + giờ trong ngày
    env_raw = [c for c in C.ENV if c not in ("hour_sin", "hour_cos")]
    ev = read(src, "environment_data", ["node_id", "timestamp"] + env_raw)
    ev = ev[ev.node_id.between(1, C.N_NODES)]
    ev["interval_id"] = ev.timestamp.map(stamps)
    assert ev.interval_id.notna().all(), "mọi dòng môi trường phải nằm trên lưới interval"
    ev["interval_id"] = ev.interval_id.astype(np.int64)
    ts = pd.to_datetime(ev.timestamp, utc=True)
    hour = (ts.dt.hour + ts.dt.minute / 60 + C.LOCAL_TZ_HOURS) % 24
    ev["hour_sin"], ev["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    x_env = to_grid(ev, C.ENV, t0, T)

    # ------------------------------------------------ nhãn 6 lớp (đơn nhãn) + mặt nạ
    cls = {c: i for i, c in enumerate(C.CLASSES)}
    lab = r[["interval_id", "node_id", "anomaly_label", "primary_scenario_event_id", "label_suppression_reason"]]
    lab = lab.merge(en[LABEL_COLS].rename(columns={"anomaly_label": "lab_e", "primary_scenario_event_id": "ev_e",
                                                   "label_suppression_reason": "sup_e"}),
                    on=["interval_id", "node_id"], how="left")
    bd = lab.lab_e == "battery_drain"
    assert (lab.anomaly_label[bd] == "normal").all(), "BD chỉ được trùng với routing normal"
    lab["label"] = lab.anomaly_label.where(~bd, "battery_drain")
    lab["event_id"] = lab.primary_scenario_event_id.where(~bd, lab.ev_e)
    masked = (lab.label == "not_applicable") | (lab.lab_e == "not_applicable")
    lab["y"] = lab.label.map(cls).fillna(C.IGNORE).astype(np.int8)
    lab.loc[masked, "y"] = C.IGNORE
    y = to_grid(lab, ["y"], t0, T, np.int8, C.IGNORE)[..., 0]

    # ------------------------------------------------ đợt bất thường theo nút + thời gian còn lại (đầu ra 2, 3)
    a = lab[(lab.y > 0) & lab.event_id.notna()].copy()
    a["t"] = a.interval_id - t0
    g = a.groupby(["event_id", "node_id"])
    eps = g.agg(cause=("label", "first"), n_cause=("label", "nunique"), t0=("t", "min"), t1=("t", "max"),
                n=("t", "size")).reset_index()
    assert (eps.n_cause == 1).all(), "một đợt chỉ một nguyên nhân"
    contiguous = (eps.t1 - eps.t0 + 1) == eps.n
    print(f"  [{block}] đợt liền mạch: {contiguous.mean():.4f} ({(~contiguous).sum()} đợt có lỗ do bị che)")
    eps["censored"] = eps.t1 == T - 1
    eps["schedule"] = eps.event_id.str.extract(r"^([A-Z0-9]+)_")[0]
    a = a.merge(eps[["event_id", "node_id", "t0", "t1", "censored"]].rename(columns={"t0": "ep_t0", "t1": "ep_t1"}),
                on=["event_id", "node_id"])
    a["t_rem"] = a.ep_t1 - a.t + 1
    a["age"] = a.t - a.ep_t0 + 1                    # chỉ dùng cho baseline Kaplan–Meier theo tuổi, KHÔNG vào mô hình
    t_rem = to_grid(a, ["t_rem"], t0, T, np.int16, 0)[..., 0]
    age = to_grid(a, ["age"], t0, T, np.int16, 0)[..., 0]
    censored = to_grid(a.assign(censored=a.censored.astype(np.int8)), ["censored"], t0, T, np.int8, 0)[..., 0] > 0

    # ------------------------------------------------ ghi
    np.save(dst / "x_net.npy", x_net)
    np.save(dst / "x_env.npy", x_env)
    np.save(dst / "parent.npy", parent)
    np.save(dst / "y.npy", y)
    np.save(dst / "t_rem.npy", t_rem)
    np.save(dst / "age.npy", age)
    np.save(dst / "censored.npy", censored)
    np.save(dst / "interval.npy", np.arange(t0, t1 + 1, dtype=np.int64))
    eps.drop(columns=["n_cause"]).to_parquet(dst / "episodes.parquet", index=False)
    meta = dict(block=block, source=str(src), interval=[t0, t1], T=T, N=C.N_NODES,
                net_columns=[c for v in C.VIEWS.values() for c in v],
                view_sizes={k: len(v) for k, v in C.VIEWS.items()}, env_columns=list(C.ENV),
                class_counts={c: int((y == i).sum()) for c, i in cls.items()}, masked=int((y == C.IGNORE).sum()),
                episodes={c: int((eps.cause == c).sum()) for c in C.CAUSES},
                source_files={p.name: [p.stat().st_size, int(p.stat().st_mtime)] for p in sorted(src.glob("*.csv"))})
    (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    shutil.copy2(src / "node_metadata.csv", dst / "node_metadata.csv")   # toạ độ nút: để chạy được chỉ với cache
    print(f"  [{block}] T={T} x_net {x_net.shape} x_env {x_env.shape} đợt {len(eps)} — {time.time() - tic:.0f} s")
    print(f"  [{block}] lớp: {meta['class_counts']} che: {meta['masked']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=list(C.BLOCKS), action="append")
    for b in ap.parse_args().block or list(C.BLOCKS):
        build(b)


if __name__ == "__main__":
    main()
