"""Gộp results/*/report.json (+ efficiency.json) thành một tệp bảng kết quả.
Test: trung bình ± độ lệch chuẩn (ddof = 1) qua 10 đoạn liền của test.

    python summary.py                 # results/SUMMARY.md — CERES chính theo CHOSEN.json
    python summary.py --main reg_r1_wd --suffix _r1 --out SUMMARY_CERES_r1.md

--suffix: hậu tố tên các lượt chạy lại theo cấu hình chính (ablation, continual learning, baseline học sâu).
"""
from __future__ import annotations

import argparse
import json

from configs import config as C

R = C.RESULTS_DIR
TASKS = ("**Ba task** — T1 = nhận diện trạng thái nút ở từng bước (6 lớp); T2 = phát hiện đợt bất thường (đoạn "
         "liên tục trên một nút, khớp khi IoU ≥ 0,5); T3 = dự báo thời gian còn lại của đợt bất thường.\n\n"
         "| Task | Chỉ số |\n|---|---|\n"
         "| T1 · nhận diện trạng thái | macro-F1 (6 lớp), PR-AUC nhị phân (bình thường / bất thường), F1 từng lớp |\n"
         "| T2 · phát hiện đợt bất thường | F1 đợt, F1 đợt theo nguyên nhân |\n"
         "| T3 · thời gian còn lại | C-index, IBS (Brier tích phân), MAE của trung vị dự báo (bước = 5 phút) |\n")
METRICS = [("macro_f1", "T1 macro-F1 ↑"), ("binary_pr_auc", "T1 PR-AUC ↑"), ("episode_f1", "T2 F1 đợt ↑"),
           ("c_index", "T3 C-index ↑"), ("ibs", "T3 IBS ↓"), ("mae_median", "T3 MAE (bước) ↓")]
CLASS_F1 = [(f"f1_{c}", c) for c in C.CLASSES]
CLASS_P = [(f"p_{c}", c) for c in C.CLASSES]
CLASS_R = [(f"r_{c}", c) for c in C.CLASSES]
EP_F1 = [(f"ep_f1_{c}", c) for c in C.CAUSES]
EP_P = [(f"ep_p_{c}", c) for c in C.CAUSES]
EP_R = [(f"ep_r_{c}", c) for c in C.CAUSES]
T1_SUM = [("macro_p", "T1 macro-P ↑"), ("macro_r", "T1 macro-R ↑"), ("macro_f1", "T1 macro-F1 ↑"),
          ("binary_pr_auc", "T1 PR-AUC nhị phân ↑")]
T2_SUM = [("episode_p", "T2 P ↑"), ("episode_r", "T2 R ↑"), ("episode_f1", "T2 F1 ↑"),
          ("episode_f1_iou3", "T2 F1 @ IoU 0,3 ↑"), ("episode_f1_iou7", "T2 F1 @ IoU 0,7 ↑"),
          ("episode_start_err", "T2 lệch đầu đợt (bước) → 0"), ("episode_end_err", "T2 lệch cuối đợt (bước) → 0")]
AUC_H = [(f"auc_h{h}", f"h = {h}") for h in C.HAZARD_EDGES]
BRIER_H = [(f"brier_h{h}", f"h = {h}") for h in C.HAZARD_EDGES]
LOWER = {"ibs", "mae_median"}


def is_t3(k: str) -> bool:
    return k in ("c_index", "ibs", "mae_median") or k.startswith(("auc_h", "brier_h"))


# head không được huấn luyện trong ablation một head ⇒ không báo chỉ số của head đó
NOT_TRAINED = {"abl_state_only": is_t3, "abl_surv_only": lambda k: not is_t3(k)}
EWC_LAMBDAS = (10, 100, 1000, 10000)


def load(name: str | None, kind: str = "report.json") -> dict | None:
    f = R / name / kind if name else None
    return json.loads(f.read_text()) if f and f.exists() else None


def skipped(name: str):
    """Hàm khoá chỉ số → True nếu không báo (head tương ứng không được huấn luyện)."""
    return next((v for k, v in NOT_TRAINED.items() if name.startswith(k)), lambda k: False)


def cell(rep: dict | None, key: str, part: str) -> str:
    v = rep.get(part, {}).get(key) if rep else None
    if v is None:
        return "—"
    return f"{v['mean']:.4f} ± {v['std']:.4f}" if part == "test" else f"{v:.4f}"


def header(first: str, cols: list[str]) -> str:
    return f"| {first} | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"


def table(rows: list[tuple[str, str]], cols: list[tuple[str, str]], part: str = "test", kind="report.json") -> str:
    md = header("Mô hình", [c[1] for c in cols])
    for label, name in rows:
        rep, skip = load(name, kind), skipped(name)
        md += f"| {label} | " + " | ".join("—" if skip(k) else cell(rep, k, part) for k, _ in cols) + " |\n"
    return md


def paired_table(main: str, rows: list[tuple[str, str]]) -> str:
    """CERES − mô hình khác trên CÙNG từng đoạn test: trung bình ± độ lệch chuẩn của hiệu, (số đoạn CERES tốt hơn)."""
    ref = load(main)["test_blocks"]
    md = header("CERES − …", [c[1] for c in METRICS])
    for label, name in rows:
        rep, skip = load(name), skipped(name)
        cells = []
        for k, _ in METRICS:
            d = [a[k] - b[k] for a, b in zip(ref, rep["test_blocks"]) if a.get(k) is not None and b.get(k) is not None] \
                if rep and not skip(k) else []
            if len(d) < 2:
                cells.append("—")
                continue
            m = sum(d) / len(d)
            s = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
            wins = sum((x < 0) if k in LOWER else (x > 0) for x in d)
            cells.append(f"{m:+.4f} ± {s:.4f} ({wins}/{len(d)})")
        md += f"| {label} | " + " | ".join(cells) + " |\n"
    return md


def cl_val_table(main: str, cl: list[tuple[str, str]]) -> str:
    """Số liệu val của thí nghiệm CL: val thích nghi = 15 % cuối phần thích nghi khối B; val A = mức quên."""
    zs, b0 = load(main, "zeroshot_adapt_val.json"), load(main, "best.json")
    rows = [(cl[0][0], zs and dict(adapt_val_loss=zs["loss"], adapt_val_macro_f1=zs["macro_f1"],
                                   A_val_loss=b0["val_loss"], A_val_macro_f1=b0["val_macro_f1"]))]
    rows += [(lab, load(n, "best.json")) for lab, n in cl[1:]]
    cols = [("adapt_val_loss", "loss val thích nghi (B) ↓"), ("adapt_val_macro_f1", "T1 macro-F1 val thích nghi (B) ↑"),
            ("A_val_loss", "loss val A ↓"), ("A_val_macro_f1", "T1 macro-F1 val A ↑")]
    md = header("Phương pháp", [c[1] for c in cols])
    for lab, b in rows:
        md += f"| {lab} | " + " | ".join(f"{b[k]:.4f}" if b and k in b else "—" for k, _ in cols) + " |\n"
    return md


def fmt_params(e: dict) -> str:
    if e.get("n_trees"):
        return f"{e['n_trees']} cây"
    n = e.get("n_params")
    if n is None:
        return "— (phi tham số)"
    return f"{n / 1e6:.2f} M" if n >= 1e5 else f"{n / 1e3:.1f} K"


def efficiency_table(rows: list[tuple[str, str, str]]) -> str:
    md = header("Mô hình", ["Task", "Tham số", "Huấn luyện: giây / epoch", "Số epoch đã chạy",
                            "Tổng thời gian huấn luyện (phút)", "Suy luận cả tập test (giây)",
                            "Độ trễ 1 bước mới, 40 nút (ms)", "Thiết bị"])
    for label, name, tasks in rows:
        e = load(name, "efficiency.json")
        if e is None:
            md += f"| {label} | {tasks} |" + " — |" * 7 + "\n"
            continue
        per_epoch = e["epochs_run"] > 0 and not name.startswith(("base_hgb", "base_km"))
        total = e["train_total_min"]
        md += (f"| {label} | {tasks} | {fmt_params(e)} | "
               + (f"{e['train_epoch_s'] + e['val_epoch_s']:.1f} | {e['epochs_run']} | " if per_epoch else "— | — | ")
               + (f"{total:.1f}" if total >= 0.1 else "< 0,1") + f" | {e['test_s']:.1f} | "
               + (f"{e['online_ms']:.2f}" if e.get("online_ms") is not None else "— (ngoại tuyến)")
               + f" | {e['device']} |\n")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", help="lượt CERES chính (mặc định: CHOSEN.json)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--out", default="SUMMARY.md")
    args = ap.parse_args()
    main_run, S = args.main or json.loads((R / "CHOSEN.json").read_text())["ceres"], args.suffix
    reg_main = main_run.removeprefix("reg_")
    by_test = args.main is not None
    wd = C.REG_GRID[reg_main].get("weight_decay", C.TRAIN["weight_decay"])

    main_rows = [("**CERES (đề xuất)**", main_run)]
    g1 = [("Graph WaveNet", f"base_gwnet{S}"), ("MTGNN", f"base_mtgnn{S}"), ("STGCN", f"base_stgcn{S}"),
          ("TimesNet", f"base_timesnet{S}"), ("iTransformer", f"base_itransformer{S}")]
    g2 = [("HistGradientBoosting — T1, T2", "base_hgb"), ("MS-TCN (nhân quả) — T1, T2", f"base_mstcn{S}"),
          ("GDN (không giám sát) — T1 nhị phân", "base_gdn"),
          ("ActionFormer (ngoại tuyến, nhìn cả tương lai) — T2", "base_actionformer"),
          ("Kaplan–Meier (biết tuổi thật của đợt) — T3", "base_km"),
          ("DeepHit (biết nguyên nhân thật) — T3", "base_deephit")]
    abl = [("CERES đầy đủ", main_run), ("− cây định tuyến động", f"abl_no_routing{S}"),
           ("− môi trường", f"abl_no_env{S}"), ("gộp sớm thay chú ý theo view", f"abl_concat{S}"),
           ("chỉ head trạng thái (T1, T2)", f"abl_state_only{S}"), ("chỉ head thời gian còn lại (T3)", f"abl_surv_only{S}")]
    cl = [("Không thích nghi (zero-shot)", main_run), ("Fine-tune", f"cl_finetune{S}")] \
        + [(f"EWC λ = {lam}", f"cl_ewc_{lam}{S}") for lam in EWC_LAMBDAS] + [("Replay", f"cl_replay{S}")]
    t1_rows = main_rows + g1 + g2[:2]
    t2_rows = main_rows + g1 + g2[:2] + g2[3:4]
    t3_rows = main_rows + g1 + g2[4:]
    reg = [(f"{k}: {v}" if v else f"{k}: mặc định", f"reg_{k}") for k, v in C.REG_GRID.items()]
    other_ceres = [(f"CERES cấu hình {r.removeprefix('reg_')} (tham khảo kích thước)", r, "T1, T2, T3")
                   for r in ("reg_r1_wd", "reg_r4_small") if r != main_run]
    eff = ([("**CERES (đề xuất)**", main_run, "T1, T2, T3")] + other_ceres
           + [(lab, n, "T1, T2, T3") for lab, n in g1]
           + [(lab.split(" — ")[0], n, lab.split(" — ")[1]) for lab, n in g2])

    sel = ("cấu hình CERES (§8) chọn theo kết quả test" if by_test
           else "cấu hình CERES (§8) chọn theo loss val nhỏ nhất")
    md = [f"# Kết quả CERES trên Data_v2 — mô hình chính: CERES {reg_main}\n",
          f"Test = 80 % cuối khối B (11/3–12/12/2025), chia {C.N_TEST_BLOCKS} đoạn liền ≈ 27,6 ngày; mỗi ô là trung bình "
          "± độ lệch chuẩn (ddof = 1) qua các đoạn. Seed 42. Trọng số của mọi mô hình = epoch có loss val nhỏ nhất; "
          f"bộ giải mã đợt và ngưỡng chọn trên val khối A; {sel}. Baseline học sâu dùng cùng công thức huấn luyện với "
          f"CERES (weight decay {wd:g}). — = mô hình không làm task / chỉ số đó. T3 chấm trên nút–bước bất thường thật.\n",
          TASKS,
          "\n## 1. So sánh chính — các mô hình làm đủ 3 task (test)\n",
          "Cùng hai head, cùng loss, cùng bộ giải mã đợt; chỉ khác backbone.\n\n", table(main_rows + g1, METRICS),
          "\n## 2. So sánh đơn task — mỗi baseline chỉ làm task ghi sau tên, so trên đúng task đó (test)\n",
          table(main_rows + g2, METRICS),
          "\n## 3. T1 — nhận diện trạng thái: đánh giá chi tiết (test)\n",
          "Chỉ số mức nút–bước. P / R / F1 của từng lớp; macro = trung bình không trọng số qua 6 lớp. "
          "PR-AUC nhị phân: bất thường (mọi nguyên nhân) so với bình thường, điểm = 1 − P(bình thường).\n\n",
          table(t1_rows, T1_SUM), "\n**F1 từng lớp:**\n\n", table(t1_rows, CLASS_F1),
          "\n**Precision từng lớp:**\n\n", table(t1_rows, CLASS_P),
          "\n**Recall từng lớp:**\n\n", table(t1_rows, CLASS_R),
          "\n## 4. T2 — phát hiện đợt bất thường: đánh giá chi tiết (test)\n",
          "Một đợt dự đoán khớp một đợt thật khi cùng nút, cùng nguyên nhân và IoU thời gian ≥ ngưỡng (mặc định 0,5; "
          "ghép một–một). P = tỉ lệ đợt dự đoán đúng, R = tỉ lệ đợt thật được tìm thấy; P / R / F1 lấy trung bình qua "
          "5 nguyên nhân. Lệch đầu / cuối đợt = trung vị (đầu/cuối dự đoán − đầu/cuối thật) trên các cặp khớp ở IoU 0,5; "
          "dương = trễ.\n\n",
          table(t2_rows, T2_SUM), "\n**F1 theo nguyên nhân (IoU 0,5):**\n\n", table(t2_rows, EP_F1),
          "\n**Precision theo nguyên nhân:**\n\n", table(t2_rows, EP_P),
          "\n**Recall theo nguyên nhân:**\n\n", table(t2_rows, EP_R),
          "\n## 5. T3 — thời gian còn lại: đánh giá theo từng tầm nhìn (test)\n",
          "Tại mỗi nút–bước đang bất thường, mô hình cho S(h) = P(đợt còn kéo dài quá h bước). Với mỗi tầm nhìn h "
          "(bước 5 phút; h = 72 ≈ 6 giờ): **AUC(h)** = khả năng xếp hạng đúng giữa đợt sẽ kết thúc trong h bước và đợt "
          "còn kéo dài hơn h bước (điểm 1 − S(h)); **Brier(h)** = sai số bình phương của xác suất dự báo. Bỏ các nút–bước "
          "bị kiểm duyệt mà chưa biết kết cục tại h. IBS ở §1 = trung bình Brier(h) qua 12 tầm nhìn.\n\n",
          "**AUC(h) ↑:**\n\n", table(t3_rows, AUC_H), "\n**Brier(h) ↓:**\n\n", table(t3_rows, BRIER_H),
          "\n## 6. Ablation — bỏ từng thành phần của CERES (test)\n", table(abl, METRICS),
          "\n**So sánh theo cặp trên cùng đoạn test** — hiệu CERES − mô hình, trung bình ± độ lệch chuẩn qua 10 đoạn; "
          "trong ngoặc: số đoạn CERES tốt hơn (với IBS, MAE: nhỏ hơn là tốt hơn).\n\n",
          paired_table(main_run, g1 + abl[1:] + cl[1:]),
          "\n**Val khối A của các ablation (tham khảo)**\n\n",
          header("Mô hình", ["loss val", "T1 macro-F1 val", "T2 F1 đợt val", "T3 C-index val"])
          + "".join(f"| {lab} | {load(n, 'best.json')['val_loss']:.4f} | {cell(load(n, 'report.json'), 'macro_f1', 'val')}"
                    f" | {cell(load(n, 'report.json'), 'episode_f1', 'val')}"
                    f" | {cell(load(n, 'report.json'), 'c_index', 'val')} |\n"
                    for lab, n in abl[:4] + g1[:1] if load(n, "best.json")),
          "\n## 7. Continual learning: khối A (PHY vá) → khối B (PHY gốc)\n",
          "Thích nghi bằng 20 % đầu khối B (có nhãn), xuất phát từ CERES chính.\n\n",
          "**Độ dẻo — test khối B:**\n\n", table(cl, METRICS),
          "\n**Độ ổn định — val khối A sau khi thích nghi (mức quên; cao hơn zero-shot = không quên):**\n\n",
          table(cl, METRICS, part="val"),
          "\n**Val dùng để chọn epoch khi thích nghi:**\n\n", cl_val_table(main_run, cl),
          "\n## 8. Chống quá khớp — lưới cấu hình CERES\n",
          "**Test:**\n\n", table(reg, METRICS),
          "\n**Val khối A:**\n\n", table(reg, METRICS, part="val"),
          "\n" + header("Cấu hình", ["tham số", "epoch tốt nhất", "loss train", "loss val"])
          + "".join(f"| {k} | {load(n, 'config.json')['n_params']:,} | {load(n, 'best.json')['epoch']} "
                    f"| {load(n, 'best.json')['train_loss']:.4f} | {load(n, 'best.json')['val_loss']:.4f} |\n"
                    for (k, n) in [(k, f"reg_{k}") for k in C.REG_GRID] if load(n, "best.json")),
          f"\nCấu hình chính: **{reg_main}**"
          + (" (kết quả test tốt nhất).\n" if by_test else " (loss val nhỏ nhất).\n"),
          "\n## 9. Hiệu năng — tham số, thời gian huấn luyện, tốc độ suy luận\n",
          "Đo lại riêng từng mô hình trên RTX 5090 (không chạy việc khác), đúng số bước lặp / batch / độ chính xác số "
          "như khi huấn luyện. **Giây / epoch** = một epoch huấn luyện + một lượt val để dừng sớm (định nghĩa epoch "
          "khác nhau giữa các họ mô hình ⇒ so **tổng thời gian**). **Tổng** = số epoch đã chạy (tới khi dừng sớm) × "
          "giây / epoch + trích đặc trưng một lần (HGB, DeepHit); HGB = trích đặc trưng + 6 lần fit warm start 10 → 200 "
          "vòng. **Suy luận cả tập test** = 79.436 bước × 40 nút (với DeepHit, KM: chỉ các nút–bước bất thường thật). "
          "**Độ trễ 1 bước mới** = thời gian cho ra dự đoán của cả 40 nút khi vừa có thêm một bước dữ liệu.\n\n",
          efficiency_table(eff)]
    (R / args.out).write_text("\n".join(md))
    print(f"→ {R / args.out}")


if __name__ == "__main__":
    main()
