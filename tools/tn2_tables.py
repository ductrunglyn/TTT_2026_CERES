"""Bảng TN2 (phản biện Ý 2): đối chứng cùng số tham số và thay đồ thị định tuyến → results/TN2.md.

    python tools/tn2_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from summary import CLASS_F1, LOWER, METRICS, header, load, paired_table, table

R = C.RESULTS_DIR
MAIN = "reg_r1_wd"
SIZE = [("**CERES** (đầy đủ)", MAIN), ("Graph WaveNet cỡ gốc", "base_gwnet_r1"),
        ("Graph WaveNet mở rộng ≈ CERES", "tn2_gwnet_l"), ("CERES gọn (32/128 kênh)", "tn2_ceres_s"),
        ("Graph WaveNet thu hẹp ≈ CERES gọn", "tn2_gwnet_s"),
        ("CERES bỏ support định tuyến, cỡ gốc", "abl_no_routing_r1"),
        ("CERES bỏ support định tuyến, mở rộng ≈ CERES", "tn2_norouting_wide")]
GRAPH = [("**CERES** — cây động có hướng, ω học", MAIN), ("cây tĩnh có hướng (cha thường gặp nhất)", "tn2_static"),
         ("cây động vô hướng", "tn2_undirected"), ("cây động có hướng, ω = 1", "tn2_unweighted")]
FOCUS = ["interference", "link_degradation", "node_failure", "congestion_burst", "battery_drain"]


def params(name: str) -> str:
    c = load(name, "config.json")
    return f"{c['n_params'] / 1e6:.3f} M" if c else "—"


def with_params(rows):
    return [(f"{lab} — {params(n)}", n) for lab, n in rows]


def paired_class(rows) -> str:
    """CERES − biến thể, F1 từng lớp trên cùng đoạn: hiệu trung bình (số đoạn CERES tốt hơn)."""
    ref = load(MAIN)["test_blocks"]
    md = header("CERES − …", [f"F1 {c}" for c in FOCUS])
    for lab, n in rows:
        rep = load(n)
        cells = []
        for c in FOCUS:
            d = np.array([a[f"f1_{c}"] - b[f"f1_{c}"] for a, b in zip(ref, rep["test_blocks"])])
            cells.append(f"{d.mean():+.4f} ({int((d > 0).sum())}/10)")
        md += f"| {lab} | " + " | ".join(cells) + " |\n"
    return md


def main() -> None:
    md = ["# TN2 — dung lượng và đồ thị định tuyến (test khối B, 10 đoạn; trung bình ± độ lệch chuẩn)\n",
          "Mọi dòng: cùng đầu vào, cửa sổ (93 + 48), head, bộ giải mã đợt (chọn trên val), công thức huấn luyện r1_wd "
          "(weight decay 0,01), chọn epoch theo loss val, seed 42. Số tham số ghi sau tên.\n",
          "## 1. Cùng số tham số\n", table(with_params(SIZE), METRICS),
          "\n**F1 từng lớp (T1):**\n\n", table(with_params(SIZE), CLASS_F1),
          "\n**Hiệu theo cặp CERES − biến thể** (số đoạn CERES tốt hơn trong ngoặc):\n\n", paired_table(MAIN, SIZE[1:]),
          "\n", paired_class(SIZE[1:]),
          "\n## 2. Thay đồ thị định tuyến, giữ nguyên số support và số tham số (1,150 M)\n",
          table(with_params(GRAPH), METRICS), "\n**F1 từng lớp (T1):**\n\n", table(with_params(GRAPH), CLASS_F1),
          "\n**Hiệu theo cặp CERES − biến thể:**\n\n", paired_table(MAIN, GRAPH[1:]), "\n", paired_class(GRAPH[1:]),
          "\n**Val khối A (tham khảo):**\n\n",
          header("Mô hình", ["loss val", "T1 macro-F1 val", "T2 F1 đợt val", "T3 C-index val"])
          + "".join(f"| {lab} | {load(n, 'best.json')['val_loss']:.4f} | {load(n)['val']['macro_f1']:.4f} | "
                    f"{load(n)['val']['episode_f1']:.4f} | {load(n)['val']['c_index']:.4f} |\n"
                    for lab, n in SIZE + GRAPH[1:] if load(n, 'best.json') and load(n))]
    (R / "TN2.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
