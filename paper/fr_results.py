"""R1, R2, R3 — hình kết quả của bài (bản v2, 2026-11-04). MỘT script ra ba hình.

Chạy:  python fr_results.py [en|vi]      (CPU)
Đọc:   CERES/results/SUMMARY_CERES_r1.md (qua summ.py), analysis_out/a6_model.json (sinh bởi a6_model.py, cần GPU),
       CERES/results/reg_r1_wd/history.json và best.json
Ra:    paper/figures/{en,vi}/R1_perclass.pdf, R2_horizon.pdf, R3_attention.pdf
  R1: (a) F1 trạng thái theo lớp (T1), (b) F1 đợt theo nguyên nhân (T2), CERES so với bốn mô hình;
  R2: (a) AUC(h), (b) Brier(h) của thời gian còn lại (T3) theo tầm nhìn h;
  R3: (a) trọng số chú ý theo view, theo lớp thật, (b) giá trị cổng môi trường theo epoch.
"""
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter

from figstyle import *                       # noqa: F401,F403
from summ import parse, ms

MODELS = ["CERES", "Graph WaveNet", "STGCN", "MS-TCN", "HistGradientBoosting"]
DISP = {"CERES": "CERES", "Graph WaveNet": "Graph WaveNet", "STGCN": "STGCN", "MS-TCN": "MS-TCN", "HistGradientBoosting": "HGB"}
MCOL = {"CERES": MODEL_COL["CERES"], "Graph WaveNet": MODEL_COL["Graph WaveNet"], "STGCN": MODEL_COL["STGCN"],
        "MS-TCN": MODEL_COL["MS-TCN"], "HistGradientBoosting": MODEL_COL["HGB"]}
TXT = {
    "en": dict(
        r1a="T1: node-state F1 per class", r1b="T2: episode F1 per cause", r1y="F1 (mean ± SD)",
        r2a="AUC of the remaining time", r2b="Brier score of the remaining time", r2x=r"horizon $h$ (5-min steps)",
        km="Kaplan–Meier (true age)", dh="DeepHit (true cause)",
        r3a="View attention by true class", r3b="Environment gate by epoch", r3x="epoch",
        r3y=r"gate $g=\tanh(a)$", sel="selected epoch", bold="bold: differs from N by ≥ 0.03",
        views=["routing", "link", "traffic", "energy"]),
    "vi": dict(
        r1a="T1: F1 trạng thái nút theo lớp", r1b="T2: F1 đợt theo nguyên nhân", r1y="F1 (trung bình ± SD)",
        r2a="AUC của thời gian còn lại", r2b="Điểm Brier của thời gian còn lại", r2x=r"tầm nhìn $h$ (bước 5 phút)",
        km="Kaplan–Meier (biết tuổi thật)", dh="DeepHit (biết nguyên nhân thật)",
        r3a="Chú ý theo view, theo lớp thật", r3b="Cổng môi trường theo epoch", r3x="epoch",
        r3y=r"cổng $g=\tanh(a)$", sel="epoch được chọn", bold="đậm: lệch ≥ 0,03 so với N",
        views=["routing", "link", "traffic", "energy"]),
}
CLS6 = ["normal"] + CAUSES


def getrow(tab, prefix):
    for r in tab["rows"]:
        if r[0].replace("**", "").startswith(prefix):
            return r


def _legend_top(P, T, y=0.13):
    P.chips(0.52, y, [(DISP[m], MCOL[m]) for m in MODELS], kind="sq", size=0.085, gap=0.16, fs=FS["small"] + 0.4)


# ------------------------------------------------------------------ R1
def draw_r1(lang, TB):
    T = TXT[lang]
    P = Page(2.22)
    _legend_top(P, T)
    top, h = 0.62, 1.33
    for (x0, w, tab, cls, ttl, tag, xt) in ((0.52, 2.18, TB[4], CLS6, T["r1a"], "(a)", 0.04),
                                           (3.12, 1.95, TB[8], CAUSES, T["r1b"], "(b)", 2.74)):
        P.title(xt, 0.42, tag, ttl)
        ax = P.ax(x0, top, w, h)
        bw = 0.8 / len(MODELS)
        for k, m in enumerate(MODELS):
            r = getrow(tab, m)
            vals = [ms(r[1 + tab["header"].index(c) - 1]) for c in cls]
            mu = np.array([v[0] for v in vals])
            sd = np.array([v[1] if v[1] is not None else 0 for v in vals])
            ax.bar(np.arange(len(cls)) + (k - (len(MODELS) - 1) / 2) * bw, mu, width=bw * 0.9, color=MCOL[m], zorder=3,
                   yerr=sd, error_kw=dict(lw=0.55, capsize=0.9, capthick=0.55, ecolor=INK, alpha=0.75, zorder=4))
        ax.set_xticks(range(len(cls)))
        ax.set_xticklabels([ABBR[c] for c in cls], fontsize=FS["tick"] + 0.2)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-0.55, len(cls) - 0.45)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
        style(ax, grid="y")
        ax.tick_params(axis="x", length=0)
        if tag == "(a)":
            ax.set_ylabel(T["r1y"])
    return P


# ------------------------------------------------------------------ R2
def draw_r2(lang, TB):
    T = TXT[lang]
    P = Page(2.46)
    hs = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 72]
    lines = [("CERES", "CERES", "-", 1.9, MCOL["CERES"]), ("Graph WaveNet", "Graph WaveNet", "-", 0.9, MCOL["Graph WaveNet"]),
             ("STGCN", "STGCN", "-", 1.1, MCOL["STGCN"]), ("Kaplan", T["km"], (0, (4, 2)), 1.1, MODEL_COL["Kaplan"]),
             ("DeepHit", T["dh"], (0, (4, 2)), 1.1, MODEL_COL["DeepHit"])]
    P.chips(0.52, 0.13, [(lab, col, ls) for _, lab, ls, _, col in lines[:3]], kind="line", size=0.085, gap=0.16,
            fs=FS["small"] + 0.4)
    P.chips(0.52, 0.30, [(lab, col, ls) for _, lab, ls, _, col in lines[3:]], kind="line", size=0.085, gap=0.16, fs=FS["small"] + 0.4)
    top, h = 0.80, 1.33
    for (x0, w, tab, ttl, tag, xt, yl, ylim, yt) in ((0.52, 2.18, TB[11], T["r2a"], "(a)", 0.04, "AUC(h)", (0.6, 1.0), [0.6, 0.7, 0.8, 0.9, 1.0]),
                                                      (3.12, 1.95, TB[12], T["r2b"], "(b)", 2.74, "Brier(h)", (0, 0.25), [0, 0.05, 0.10, 0.15, 0.20, 0.25])):
        P.title(xt, 0.60, tag, ttl)
        ax = P.ax(x0, top, w, h)
        for pre, lab, ls, lw, col in lines:
            r = getrow(tab, pre)
            mu = [ms(c)[0] for c in r[1:]]
            ax.plot(hs, mu, ls=ls, lw=lw, color=col, zorder={"CERES": 3, "Graph WaveNet": 4}.get(pre, 2),
                    marker="o" if pre == "CERES" else None, ms=2.4, mec="white", mew=0.3)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 80)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 72])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "72"])
        ax.xaxis.set_minor_locator(FixedLocator([3, 6, 12, 24, 48]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{v:g}" for v in yt])
        ax.set_xlabel(T["r2x"], labelpad=2)
        ax.set_ylabel(yl)
        style(ax, grid="y")
    return P


# ------------------------------------------------------------------ R3
def draw_r3(lang, hist, best, al):
    T = TXT[lang]
    P = Page(2.28)
    P.title(0.04, 0.12, "(a)", T["r3a"])
    A = np.array(al["alpha"])
    cls = al["classes"]
    base = A[0]
    x0, y0, cw, rh = 0.62, 0.62, 0.66, 0.235
    cm = LinearSegmentedColormap.from_list("b", ["#F6FAFE", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"])
    vmin, vmax = 0.10, 0.40
    ax = P.ax(x0, y0, 4 * cw, 6 * rh)
    ax.pcolormesh(np.arange(5), np.arange(7), A, cmap=cm, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1.3)
    ax.set_xlim(0, 4)
    ax.set_ylim(6, 0)
    ax.axis("off")
    for i in range(6):
        for j in range(4):
            col = cm((A[i, j] - vmin) / (vmax - vmin))
            d = A[i, j] - base[j]
            ax.text(j + 0.5, i + 0.5, num(A[i, j], 2), ha="center", va="center", fontsize=FS["cell"] + 0.4, color=text_on(col),
                    fontweight="bold" if (i > 0 and abs(d) >= 0.03) else "normal")
    for j, v in enumerate(T["views"]):                                  # tiêu đề cột: ô màu view
        P.ov.add_patch(Rectangle((x0 + j * cw + 0.02, y0 - 0.22), cw - 0.04, 0.185, fc=VCOL[v], ec="none"))
        P.text(x0 + j * cw + cw / 2, y0 - 0.128, v, ha="center", fontsize=FS["small"] + 0.3, fontweight="bold", color=text_on(VCOL[v]))
    for i, c in enumerate(cls):
        yy = y0 + (i + 0.5) * rh
        P.ov.add_patch(Rectangle((0.06, yy - 0.045), 0.09, 0.09, fc=CCOL[c], ec="none"))
        P.text(0.20, yy, ABBR[c], ha="left", fontsize=FS["tick"] + 0.2, fontweight="bold")
    P.text(x0, y0 + 6 * rh + 0.14, T["bold"], ha="left", fontsize=FS["small"], color=MUTED)
    # (b)
    P.title(3.38, 0.12, "(b)", T["r3b"])
    ep = [h["epoch"] for h in hist]
    g = [h["env_gate"] for h in hist]
    bx = P.ax(3.82, 0.46, 1.27, 1.34)
    bx.plot(ep, g, "-o", color=VCOL["environment"], ms=2.8, lw=1.2, mec="white", mew=0.4, zorder=3)
    bx.axvline(best, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
    bx.set_ylim(0, 0.10)
    bx.set_xlim(-0.5, max(ep) + 0.5)
    bx.set_yticks([0, 0.05, 0.10])
    bx.set_yticklabels(["0", "0.05", "0.10"])
    bx.xaxis.set_major_locator(MultipleLocator(4))
    bx.set_xlabel(T["r3x"], labelpad=2)
    bx.set_ylabel(T["r3y"])
    bx.text(best + 0.35, 0.011, T["sel"], fontsize=FS["small"] - 0.2, color=MUTED, ha="left", va="center")
    style(bx, grid="y")
    return P


if __name__ == "__main__":
    TB = parse()
    hist = json.load(open(REPO + "/results/reg_r1_wd/history.json"))
    best = json.load(open(REPO + "/results/reg_r1_wd/best.json"))["epoch"]
    al = load_json("a6_model.json")["alpha_test"]
    for lg in parse_langs():
        for name, P in (("R1_perclass", draw_r1(lg, TB)), ("R2_horizon", draw_r2(lg, TB)), ("R3_attention", draw_r3(lg, hist, best, al))):
            bad = audit(P.fig, f"{name}/{lg}")
            P.save(name, lg)
            print(f"{name} [{lg}] xong, {bad} cảnh báo bố cục, cao {P.H:.2f} in")
