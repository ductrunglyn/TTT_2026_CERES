"""F06 — Môi trường và sự lệch chế độ (bản v2, 2026-11-04).

Chạy:  python f06_env_shift.py [en|vi]      (CPU; đọc analysis_out/a5_envcorr.csv, a5_shift.csv)
Ra:    paper/figures/{en,vi}/F06_env_shift.pdf
  (a) tương quan Pearson giữa 7 biến môi trường (hàng) và 8 kênh mạng (cột) trên các nút–bước bình thường của khối A;
  (b) 8 chênh lệch chuẩn hoá lớn nhất giữa khối A (bước huấn luyện) và phần thích nghi của khối B, bước bình thường;
      dấu = (trung bình B − trung bình A) / độ lệch chuẩn gộp.
"""

from matplotlib.colors import TwoSlopeNorm

from figstyle import *                       # noqa: F401,F403

ROWS = ["light", "air_temperature", "air_humidity", "soil_temperature", "soil_humidity", "ph", "ec"]
COLS = ["energy_harvested_j", "soc", "rssi_dbm", "snr_db", "pdr", "etx", "avg_queue_length", "radio_awake_s"]
CLAB = ["harvest", "SOC", "RSSI", "SNR", "PDR", "ETX", "queue", "awake"]
TXT = {
    "en": dict(a="Environment vs network (Pearson $r$)", b="Block B vs A, normal steps",
               rows=["light", "air temp.", "air humid.", "soil temp.", "soil humid.", "pH", "EC"],
               xb="standardised difference B − A", lo="lower in B", hi="higher in B", r="r",
               nm={"soc": "SOC", "retransmission_count": "MAC retries", "metric_observed": "link observed",
                   "radio_rx_airtime_s": "RX airtime", "energy_rx_j": "RX energy", "energy_harvested_j": "harvested energy",
                   "one_hop_delay_missing": "delay missing", "sample_age_missing": "sample age missing",
                   "csma_backoff_count": "CSMA back-offs", "mac_tx_drop_count": "MAC TX drops"}),
    "vi": dict(a="Môi trường và mạng (tương quan Pearson $r$)", b="Khối B so với A, bước bình thường",
               rows=["ánh sáng", "nhiệt độ (khí)", "độ ẩm (khí)", "nhiệt độ (đất)", "độ ẩm (đất)", "pH", "EC"],
               xb="chênh lệch chuẩn hoá B − A", lo="thấp hơn ở B", hi="cao hơn ở B", r="r",
               nm={"soc": "SOC", "retransmission_count": "MAC retries", "metric_observed": "liên kết quan sát",
                   "radio_rx_airtime_s": "RX airtime", "energy_rx_j": "RX energy", "energy_harvested_j": "năng lượng thu",
                   "one_hop_delay_missing": "thiếu độ trễ", "sample_age_missing": "thiếu tuổi mẫu",
                   "csma_backoff_count": "CSMA back-offs", "mac_tx_drop_count": "MAC TX drops"}),
}
NEG, POS = "#D55E00", "#0072B2"


def draw(lang):
    T = TXT[lang]
    cor = pd.read_csv(ANA + "a5_envcorr.csv", index_col=0)
    shift = pd.read_csv(ANA + "a5_shift.csv")
    M = cor.loc[ROWS, COLS].to_numpy()
    P = Page(2.62)
    # ---------------- (a) ---------------------------------------------------------------------
    P.title(0.04, 0.12, "(a)", T["a"])
    x0, y0, cw, rh = 0.80, 0.80, 0.256, 0.238
    ax = P.ax(x0, y0, 8 * cw, 7 * rh)
    norm = TwoSlopeNorm(0, -1, 1)
    cmap = plt.get_cmap("RdBu_r")
    ax.pcolormesh(np.arange(9), np.arange(8), M, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.2)
    ax.set_xlim(0, 8)
    ax.set_ylim(7, 0)
    ax.axis("off")
    for i in range(7):
        for j in range(8):
            col = cmap(norm(M[i, j]))
            ax.text(j + 0.5, i + 0.5, num(M[i, j], 2), ha="center", va="center", fontsize=5.5,
                    color=text_on(col), fontweight="bold" if abs(M[i, j]) >= 0.3 else "normal")
    ax.plot([2, 2], [0, 7], color="white", lw=3.0, solid_capstyle="butt")           # tách nhóm năng lượng | liên kết–lưu lượng
    for j, lab in enumerate(CLAB):                                                   # nhãn cột xoay 40°, neo ở đáy
        P.text(x0 + (j + 0.5) * cw - 0.02, y0 - 0.05, lab, rotation=40, rotation_mode="anchor", ha="left", va="bottom",
               fontsize=FS["small"] + 0.3, color=INK)
    for i, lab in enumerate(T["rows"]):
        P.text(x0 - 0.06, y0 + (i + 0.5) * rh, lab, ha="right", fontsize=FS["tick"] + 0.1)
    cax = P.ax(x0 + 8 * cw + 0.10, y0, 0.085, 7 * rh)
    cax.imshow(np.linspace(1, -1, 256)[:, None], aspect="auto", cmap=cmap, norm=norm, extent=[0, 1, -1, 1])
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([-1, 0, 1])
    cax.set_yticklabels(["−1", "0", "1"])
    cax.tick_params(axis="y", length=2, labelsize=FS["tick"] - 0.2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    P.text(x0 + 8 * cw + 0.145, y0 - 0.10, T["r"], ha="center", fontsize=FS["small"], color=MUTED, style="italic")
    # ---------------- (b) ---------------------------------------------------------------------
    xb0 = 3.30
    P.title(xb0, 0.12, "(b)", T["b"])
    sel = shift.reindex(shift.smd.abs().sort_values(ascending=False).index).head(8)
    n = len(sel)
    top, h = 0.38, 1.66
    bx = P.ax(4.16, top, 0.96, h)
    yy = np.arange(n)
    v = sel.smd.to_numpy()
    bx.barh(yy, v, color=[NEG if s < 0 else POS for s in v], height=0.66, zorder=3)
    bx.set_ylim(n - 0.5, -0.5)
    bx.set_xlim(-1.40, 0.95)
    bx.axvline(0, color=INK, lw=0.6, zorder=4)
    bx.set_yticks([])
    bx.set_xticks([-1, -0.5, 0, 0.5])
    bx.set_xticklabels(["−1", "−0.5", "0", "0.5"])
    bx.set_xlabel(T["xb"], labelpad=2, loc="right")
    style(bx, grid="x", left=False)
    bx.spines["left"].set_visible(False)
    for i, (s, f) in enumerate(zip(v, sel.feature)):
        inside = abs(s) > 0.80
        if inside:
            bx.text(s / 2, i, num(s, 2), ha="center", va="center", fontsize=FS["small"] - 0.2, color="white", fontweight="bold", zorder=5)
        else:
            bx.text(s + (0.05 if s > 0 else -0.05), i, num(s, 2, sign=True), ha="left" if s > 0 else "right", va="center",
                    fontsize=FS["small"] - 0.2, zorder=5)
        P.text(4.12, top + (i + 0.5) / n * h, T["nm"].get(f, f), ha="right", fontsize=FS["tick"])
    P.chips(5.12, top + h + 0.43, [(T["lo"], NEG), (T["hi"], POS)], kind="sq", size=0.08, gap=0.12, ha="right")
    return P


if __name__ == "__main__":
    for lg in parse_langs():
        P = draw(lg)
        bad = audit(P.fig, f"F06/{lg}")
        P.save("F06_env_shift", lg)
        print(f"F06_env_shift [{lg}] xong, {bad} cảnh báo bố cục, cao {P.H:.2f} in")
