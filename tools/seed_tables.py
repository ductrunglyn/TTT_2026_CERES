"""Bảng nhiều seed huấn luyện (seed 42 = lượt gốc, 43–46 = lượt hậu tố _s<seed>) → results/SEEDS.md + SEEDS.json.

Mỗi lượt: điểm test = trung bình 10 đoạn (report.json; F1 sự kiện từ events.json, tự chấm nếu thiếu). Báo:
  * theo seed: trung bình ± độ lệch chuẩn qua seed (ddof = 1), khoảng tin cậy 95 % theo t của trung bình qua seed;
  * hiệu ghép cặp CERES − đối chứng trên CÙNG seed: trung bình ± độ lệch chuẩn qua seed, số seed CERES hơn;
  * hiệu ghép cặp trên mọi cặp (seed, đoạn): trung bình, số cặp CERES hơn — mô tả, KHÔNG thay cho biến động theo seed;
  * riêng biến động theo đoạn thời gian: độ lệch chuẩn qua 10 đoạn của lượt seed 42 (mô tả).

    python tools/seed_tables.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C

R = C.RESULTS_DIR
SEEDS = (42, 43, 44, 45, 46)
METRICS = [("macro_f1", "T1 macro-F1 ↑"), ("binary_pr_auc", "T1 PR-AUC ↑"), ("episode_f1", "T2 F1 đợt ↑"),
           ("event_f1", "F1 sự kiện ↑"), ("c_index", "T3 C-index ↑"), ("ibs", "T3 IBS ↓"), ("mae_median", "T3 MAE ↓")]
LOWER = {"ibs", "mae_median"}
MAIN = [("CERES (1,15 M)", "reg_r1_wd"), ("Graph WaveNet cỡ gốc (0,90 M)", "base_gwnet_r1"),
        ("Graph WaveNet mở rộng (1,16 M)", "tn2_gwnet_l")]
PAIRS = [("CERES − Graph WaveNet cỡ gốc", "reg_r1_wd", "base_gwnet_r1"),
         ("CERES − Graph WaveNet mở rộng (cùng cỡ)", "reg_r1_wd", "tn2_gwnet_l"),
]
OTHERS = [("MTGNN", "base_mtgnn_r1"), ("STGCN", "base_stgcn_r1"), ("TimesNet", "base_timesnet_r1"),
          ("iTransformer", "base_itransformer_r1"), ("MS-TCN (T1, T2)", "base_mstcn_r1"),
          ("PA-DCL (0,46 M)", "base_padcl_r1")]
CDC = [("CERES: FiLM có cổng tanh(a), a₀ = 0", "reg_r1_wd"), ("bỏ môi trường", "abl_no_env_r1"),
       ("FiLM không cổng", "cdc_film"), ("nối [h ‖ e] (concat)", "cdc_concat"),
       ("cổng phụ thuộc đầu vào (gated fusion)", "cdc_gated"), ("môi trường là view thứ năm của chú ý", "cdc_view"),
       ("môi trường bị tráo theo ngày", "cdc_shuffled"), ("chỉ giờ trong ngày", "cdc_time_only"),
       ("chỉ 7 biến vật lý + cờ thiếu", "cdc_phys_only")]
ABL = [("CERES", "reg_r1_wd"), ("− support định tuyến", "abl_no_routing_r1"),
       ("gộp sớm thay chú ý theo view", "abl_concat_r1"),
       ("trung bình đều thay chú ý (giữ 4 stem và nhánh cạnh)", "abl_mean_r1"), ("chỉ head trạng thái", "abl_state_only_r1"),
       ("chỉ head thời gian còn lại", "abl_surv_only_r1"), ("cây tĩnh có hướng", "tn2_static"),
       ("cây động vô hướng (một ma trận ở hai ô)", "tn2_undirected"),
       ("cây động vô hướng, hai chuẩn hoá khác nhau", "tn2_undirected2"), ("cây động có hướng, ω = 1", "tn2_unweighted"),
       ("bỏ support định tuyến, mở rộng ≈ CERES", "tn2_norouting_wide")]
SKIP = {"abl_state_only_r1": lambda k: k in ("c_index", "ibs", "mae_median"),
        "abl_surv_only_r1": lambda k: k not in ("c_index", "ibs", "mae_median"),
        "base_mstcn_r1": lambda k: k in ("c_index", "ibs", "mae_median")}


def run_name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_s{seed}"


def blocks(base: str, seed: int) -> list[dict] | None:
    """Điểm 10 đoạn test của một lượt (gồm F1 sự kiện nếu có)."""
    n = run_name(base, seed)
    f = R / n / "report.json"
    if not f.exists():
        return None
    rows = [dict(r) for r in json.loads(f.read_text()).get("test_blocks", [])]
    if not rows:
        return None
    ev = R / n / "events.json"
    if not ev.exists() and "prob" in np.load(R / n / "pred_val.npz").files:
        import event_eval                                           # chấm sự kiện cho lượt mới (CPU, ~30 s)
        event_eval.evaluate(n, *TRUTH())
    if ev.exists():
        for r, e in zip(rows, json.loads(ev.read_text())["test_blocks"]):
            r["event_f1"] = e["f1"]
    return rows


_TRUTH = {}


def TRUTH():
    if not _TRUTH:
        from report import Truth
        _TRUTH["v"] = (Truth("A"), Truth("B"))
    return _TRUTH["v"]


def seed_means(base: str) -> dict[int, dict]:
    out = {}
    for s in SEEDS:
        b = blocks(base, s)
        if b:
            out[s] = {k: float(np.mean([r[k] for r in b if r.get(k) is not None]))
                      for k, _ in METRICS if any(r.get(k) is not None for r in b)}
    return out


def ci(v: np.ndarray) -> str:
    if len(v) < 2:
        return f"{v.mean():.3f} (1 seed)"
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f} [{v.mean() - h:.3f}; {v.mean() + h:.3f}]"


def model_table(rows: list[tuple[str, str]]) -> str:
    md = "| Mô hình | số seed | " + " | ".join(m[1] for m in METRICS) + " |\n|---|---|" + "---|" * len(METRICS) + "\n"
    for lab, base in rows:
        sm, skip = seed_means(base), SKIP.get(base, lambda k: False)
        cells = []
        for k, _ in METRICS:
            v = np.array([sm[s][k] for s in sm if k in sm[s]])
            cells.append("—" if skip(k) or not len(v) else ci(v))
        md += f"| {lab} | {len(sm)} | " + " | ".join(cells) + " |\n"
    return md


def paired_table(pairs: list[tuple[str, str, str]]) -> str:
    md = ("| Cặp | số seed | " + " | ".join(m[1] for m in METRICS)
          + " |\n|---|---|" + "---|" * len(METRICS) + "\n")
    for lab, a, b in pairs:
        sa, sb = seed_means(a), seed_means(b)
        common = sorted(set(sa) & set(sb))
        skip = lambda k: SKIP.get(a, lambda _: False)(k) or SKIP.get(b, lambda _: False)(k)
        cells = []
        for k, _ in METRICS:
            d = np.array([sa[s][k] - sb[s][k] for s in common if k in sa[s] and k in sb[s]])
            if skip(k) or not len(d):
                cells.append("—")
                continue
            wins = int(((d < 0) if k in LOWER else (d > 0)).sum())
            sd = f" ± {d.std(ddof=1):.3f}" if len(d) > 1 else ""
            # mọi cặp (seed, đoạn)
            seg = [x[k] - y[k] for s in common for x, y in zip(blocks(a, s), blocks(b, s))
                   if x.get(k) is not None and y.get(k) is not None]
            sw = int(sum((v < 0) if k in LOWER else (v > 0) for v in seg))
            cells.append(f"{d.mean():+.3f}{sd} ({wins}/{len(d)} seed; {sw}/{len(seg)} cặp seed×đoạn)")
        md += f"| {lab} | {len(common)} | " + " | ".join(cells) + " |\n"
    return md


def vs_ref_table(rows: list[tuple[str, str]]) -> str:
    """Biến thể − CERES đầy đủ trên cùng seed."""
    ref = rows[0][1]
    return paired_table([(f"{lab} − CERES", base, ref) for lab, base in rows[1:]])


def segment_sd(rows: list[tuple[str, str]]) -> str:
    md = "| Mô hình | " + " | ".join(m[1] for m in METRICS) + " |\n|---|" + "---|" * len(METRICS) + "\n"
    for lab, base in rows:
        b = blocks(base, 42)
        md += f"| {lab} | " + " | ".join(
            f"{np.std([r[k] for r in b if r.get(k) is not None], ddof=1):.3f}" if b and any(r.get(k) is not None for r in b)
            else "—" for k, _ in METRICS) + " |\n"
    return md


def main() -> None:
    md = ["# Nhiều seed huấn luyện — test khối B\n\n",
          "Seed 42 = lượt gốc; 43–46 = lượt mới, cùng công thức (r1_wd), chỉ đổi seed khởi tạo và lấy mẫu cửa sổ. Mỗi "
          "ô của bảng theo seed: trung bình qua seed của (trung bình 10 đoạn) ± độ lệch chuẩn qua seed [khoảng tin cậy "
          "95 % theo t]. Bảng hiệu: CERES − đối chứng trên cùng seed, trung bình ± độ lệch chuẩn qua seed (số seed CERES "
          "hơn; số cặp seed × đoạn CERES hơn). Cùng một lượt mô phỏng và một lịch sự kiện: khoảng bất định ở đây chỉ phản "
          "ánh khởi tạo lại mô hình, không phản ánh lịch sự kiện khác.\n",
          "\n## 1. CERES và Graph WaveNet ở ba độ rộng\n\n", model_table(MAIN),
          "\n**Hiệu ghép cặp trên cùng seed:**\n\n", paired_table(PAIRS),
          "\n**Biến động theo đoạn thời gian (mô tả, seed 42): độ lệch chuẩn qua 10 đoạn**\n\n", segment_sd(MAIN),
          "\n## 2. Cắt bỏ cơ chế đưa môi trường vào (cơ chế mới)\n\n", model_table(CDC),
          "\n**Biến thể − CERES trên cùng seed:**\n\n", vs_ref_table(CDC),
          "\n## 3. Các baseline đa task còn lại\n\n", model_table(OTHERS),
          "\n**CERES − baseline trên cùng seed:**\n\n",
          paired_table([(f"CERES − {lab}", "reg_r1_wd", base) for lab, base in OTHERS]),
          "\n## 4. Cắt bỏ các thành phần khác và đồ thị định tuyến\n\n", model_table(ABL),
          "\n**Biến thể − CERES trên cùng seed:**\n\n", vs_ref_table(ABL)]
    (R / "SEEDS.md").write_text("".join(md))
    allruns = {base: seed_means(base) for _, base in MAIN + CDC + OTHERS + ABL}
    (R / "SEEDS.json").write_text(json.dumps(allruns, indent=1))
    print("→ results/SEEDS.md")


if __name__ == "__main__":
    main()
