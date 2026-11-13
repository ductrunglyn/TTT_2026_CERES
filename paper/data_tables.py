"""Bảng mô tả dữ liệu của bài: loại lỗi được bơm (Table "Injected fault types") và các tập của hai khối
(Table "Sets of the two simulation blocks"). Chỉ đọc cache/ (sinh bởi data/build_arrays.py), không cần GPU.

    python paper/data_tables.py
"""
import os
import sys

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
from configs import config as C  # noqa: E402
from data.dataset import PART, split_codes  # noqa: E402

SHORT = dict(congestion_burst="CB", interference="INT", link_degradation="LD", node_failure="NF", battery_drain="BD")


def faults() -> pd.DataFrame:
    rows = {}
    for b in "AB":
        e = pd.read_parquet(f"cache/{b}/episodes.parquet")
        y = np.load(f"cache/{b}/y.npy")
        valid = (y != C.IGNORE).sum()
        for i, c in enumerate(C.CLASSES):
            if c == "normal":
                continue
            d = e[e.cause == c]
            r = rows.setdefault(SHORT[c], {})
            r[f"events {b}"] = d.event_id.nunique()
            r[f"node-episodes {b}"] = len(d)
            if b == "A":
                r["nodes per event (median)"] = d.groupby(["event_id", "t0"]).size().median()
                r["share of node-steps A (%)"] = round(100 * (y == i).sum() / valid, 1)
                r["median duration A (steps)"] = (d.t1 - d.t0 + 1).median()
    return pd.DataFrame(rows).T


def partitions() -> pd.DataFrame:
    rows = []
    for b in "AB":
        e = pd.read_parquet(f"cache/{b}/episodes.parquet")
        code = split_codes(b, len(np.load(f"cache/{b}/y.npy", mmap_mode="r")))
        for part, k in PART.items():
            st = np.flatnonzero(code == k)
            if len(st):
                rows.append(dict(block=b, set=part, steps=len(st), node_steps=len(st) * C.N_NODES,
                                 episodes_starting=int(np.isin(e.t0, st).sum()) if part != "purge" else None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print("Injected fault types (A / B)\n", faults().to_string(), "\n")
    print("Sets of the two blocks\n", partitions().to_string(index=False))
