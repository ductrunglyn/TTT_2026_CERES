"""F05 — Dữ liệu cho biết gì về nhận diện và tiên lượng, khối A (bản v2, 2026-11-04).

Chạy:  python f05_signals.py [en|vi]      (CPU; đọc analysis_out/a4_auc.csv, a5_early.json,
                                                                       CERES/cache/A/episodes.parquet)
Ra:    paper/figures/{en,vi}/F05_signals.pdf
  (a) AUC tốt nhất của một kênh đơn, theo view (hàng) và nguyên nhân (cột), kèm tên kênh;
  (b) tương quan Spearman giữa mức nặng ở bốn bước đầu và thời lượng đợt;
  (c) phân bố thời lượng đợt (điểm = trung vị, thanh = khoảng tứ phân vị).
"""

from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

from figstyle import *                       # noqa: F401,F403

SHORT = {'dropped_source_samples': 'drops', 'source_generated_packets': 'generated pkts', 'energy_rx_j': 'RX energy',
         'radio_rx_airtime_s': 'RX airtime', 'pdr': 'PDR', 'snr_db': 'SNR', 'rssi_dbm': 'RSSI', 'offered_load_bps': 'load',
         'avg_queue_length': 'queue length', 'tx_attempted_packets': 'TX attempts', 'radio_awake_s': 'awake time',
         'energy_sleep_j': 'sleep energy', 'energy_idle_j': 'idle energy', 'degradation_flag': 'degr. flag',
         'energy_tx_j': 'TX energy', 'mean_sample_age_at_delivery_s': 'sample age', 'ec': 'EC', 'route_valid': 'route valid',
         'sink_reachable_flag': 'reachable', 'link_present': 'link present', 'network_dropped_source_samples': 'dropped samples',
         'source_transmitted_packets': 'source TX', 'generated_packets': 'generated pkts', 'parent_change_flag': 're-parenting',
         'rank': 'rank', 'light': 'light', 'air_humidity': 'air humidity', 'air_temperature': 'air temp.', 'hour_sin': 'hour',
         'hour_cos': 'hour', 'hop_count_to_sink': 'hops', 'mac_tx_drop_count': 'MAC drops', 'csma_backoff_count': 'backoff',
         'etx': 'ETX', 'tx_attempts': 'TX attempts', 'successful_deliveries': 'deliveries', 'metric_observed': 'link observed'}
TXT = {
    "en": dict(a="Best single-channel AUC, by view and cause", b="Early severity vs duration", c="Episode duration",
               xb=r"Spearman $\rho$ with duration", xc="duration (steps)", cb="AUC", med="median", iqr="interquartile range"),
    "vi": dict(a="AUC tốt nhất của một kênh đơn, theo view và nguyên nhân", b="Mức nặng sớm và thời lượng đợt",
               c="Thời lượng đợt", xb=r"Spearman $\rho$ với thời lượng", xc="thời lượng (bước)", cb="AUC",
               med="trung vị", iqr="khoảng tứ phân vị"),
}


def draw(lang):
    T = TXT[lang]
    tab = pd.read_csv(ANA + "a4_auc.csv", index_col=[0, 1])
    early = load_json("a5_early.json")
    ep = pd.read_parquet(REPO + "/cache/A/episodes.parquet")
    ep = ep[~ep.censored].copy()
    ep["dur"] = ep.t1 - ep.t0 + 1
    P = Page(4.46)
    # ---------------- (a) bản đồ nhiệt ---------------------------------------------------------
    P.title(0.04, 0.12, "(a)", T["a"])
    cw, ch, x0, y0, hh = 0.70, 0.33, 0.98, 0.52, 0.19
    M = np.zeros((5, 5))
    lab = [[""] * 5 for _ in range(5)]
    for i, v in enumerate(VIEWS):
        for j, c in enumerate(CAUSES):
            s = tab.loc[v][c]
            M[i, j] = s.max()
            lab[i][j] = SHORT.get(s.idxmax(), s.idxmax())
    cm = LinearSegmentedColormap.from_list("b", ["#F6FAFE", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
    vmin, vmax = 0.5, 0.85
    ax = P.ax(x0, y0, 5 * cw, 5 * ch)
    ax.pcolormesh(np.arange(6), np.arange(6), M, cmap=cm, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1.4)
    ax.set_xlim(0, 5)
    ax.set_ylim(5, 0)
    ax.axis("off")
    for i in range(5):
        for j in range(5):
            col = cm((M[i, j] - vmin) / (vmax - vmin))
            tc = text_on(col)
            ax.text(j + 0.5, i + 0.37, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=tc)
            ax.text(j + 0.5, i + 0.75, lab[i][j], ha="center", va="center", fontsize=FS["small"] - 0.3, color=tc)
    for j, c in enumerate(CAUSES):                                    # tiêu đề cột: ô màu nguyên nhân
        P.ov.add_patch(Rectangle((x0 + j * cw + 0.02, y0 - hh - 0.03), cw - 0.04, hh, fc=CCOL[c], ec="none"))
        P.text(x0 + j * cw + cw / 2, y0 - hh / 2 - 0.03, ABBR[c], ha="center", fontsize=FS["small"] + 0.4, fontweight="bold",
               color=text_on(CCOL[c]))
    for i, v in enumerate(VIEWS):                                     # nhãn hàng: ô màu view + tên
        yy = y0 + i * ch + ch / 2
        P.ov.add_patch(Rectangle((0.06, yy - 0.045), 0.09, 0.09, fc=VCOL[v], ec="none"))
        P.text(0.20, yy, v, ha="left", fontsize=FS["tick"] + 0.2)
    cax = P.ax(x0 + 5 * cw + 0.16, y0, 0.10, 5 * ch)                  # thanh màu
    cax.imshow(np.linspace(vmax, vmin, 256)[:, None], aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, extent=[0, 1, vmin, vmax])
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([0.5, 0.6, 0.7, 0.8])
    cax.set_yticklabels(["0.5", "0.6", "0.7", "0.8"])
    cax.tick_params(axis="y", length=2, labelsize=FS["tick"] - 0.2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    P.text(x0 + 5 * cw + 0.21, y0 - hh / 2 - 0.03, T["cb"], ha="center", fontsize=FS["small"], color=MUTED)
    # ---------------- (b) Spearman --------------------------------------------------------------
    yb = 2.42
    P.title(0.04, yb, "(b)", T["b"])
    top, h = yb + 0.30, 1.40
    bx = P.ax(1.12, top, 1.36, h)
    rho = [early[c][0][1] for c in CAUSES]
    fn = [early[c][0][0] for c in CAUSES]
    bx.barh(range(5), rho, color=[CCOL[c] for c in CAUSES], height=0.62, zorder=3)
    bx.set_ylim(4.55, -0.55)
    bx.set_xlim(-0.88, 0.88)
    bx.axvline(0, color=INK, lw=0.6, zorder=4)
    bx.set_yticks([])
    bx.set_xticks([-0.5, 0, 0.5])
    bx.set_xticklabels(["−0.5", "0", "0.5"])
    bx.set_xlabel(T["xb"], labelpad=2)
    style(bx, grid="x", left=False)
    bx.spines["left"].set_visible(False)
    for i, (r, c) in enumerate(zip(rho, CAUSES)):
        bx.text(r + (0.035 if r > 0 else -0.035), i, num(r, 2), ha="left" if r > 0 else "right", va="center",
                fontsize=FS["small"], color=INK, zorder=5)
        yy = top + (i + 0.55) / 5.1 * h
        P.ov.add_patch(Rectangle((0.06, yy - 0.12), 0.09, 0.09, fc=CCOL[c], ec="none"))
        P.text(0.20, yy - 0.075, ABBR[c], ha="left", fontsize=FS["tick"] + 0.2, fontweight="bold")
        P.text(0.20, yy + 0.065, SHORT.get(fn[i], fn[i]), ha="left", fontsize=FS["small"] - 0.2, color=MUTED)
    # ---------------- (c) thời lượng -------------------------------------------------------------
    xc0 = 2.82
    P.title(xc0 - 0.30, yb, "(c)", T["c"])
    cx = P.ax(xc0 + 0.20, top, 5.07 - xc0 - 0.20, h)
    grid = np.linspace(0, 72, 300)
    for i, c in enumerate(CAUSES):
        d = ep[ep.cause == c].dur.to_numpy()
        d = d[d <= 72].astype(float)
        dens = gaussian_kde(d, bw_method=0.22)(grid)
        dens = dens / dens.max() * 0.40
        cx.fill_between(grid, i - dens, i + dens, color=CCOL[c], alpha=0.92, lw=0, zorder=2)
        q = np.percentile(d, [25, 50, 75])
        cx.plot([q[0], q[2]], [i, i], color=INK, lw=2.0, solid_capstyle="butt", zorder=4)
        cx.plot([q[1]], [i], "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=5)
    cx.set_ylim(4.55, -0.55)
    cx.set_xlim(0, 75)
    cx.set_yticks(range(5))
    cx.set_yticklabels([ABBR[c] for c in CAUSES], fontweight="bold", color=INK)
    cx.set_xticks([0, 24, 48, 72])
    cx.set_xlabel(T["xc"], labelpad=2)
    style(cx, grid="x")
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    # khoá đọc hình (c): trung vị / khoảng tứ phân vị, căn phải trên hàng tiêu đề
    kx = 5.07
    t = P.text(kx, yb, T["iqr"], ha="right", fontsize=FS["small"], color=MUTED)
    w1 = P.width_of(t)
    P.ov.plot([kx - w1 - 0.30, kx - w1 - 0.08], [yb, yb], color=INK, lw=2.0, solid_capstyle="butt")
    t2 = P.text(kx - w1 - 0.38, yb, T["med"], ha="right", fontsize=FS["small"], color=MUTED)
    w2 = P.width_of(t2)
    P.ov.plot([kx - w1 - 0.38 - w2 - 0.09], [yb], "o", ms=3.4, mfc="white", mec=INK, mew=0.8)
    return P


if __name__ == "__main__":
    for lg in parse_langs():
        P = draw(lg)
        bad = audit(P.fig, f"F05/{lg}")
        P.save("F05_signals", lg)
        print(f"F05_signals [{lg}] xong, {bad} cảnh báo bố cục, cao {P.H:.2f} in")
