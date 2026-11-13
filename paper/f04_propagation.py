"""F04 — Lỗi lan theo cây định tuyến, khối A (bản v2, 2026-11-04).

Chạy:  python f04_propagation.py [en|vi]      (CPU; đọc analysis_out/a1, a7, a8)
Ra:    paper/figures/{en,vi}/F04_propagation.pdf
  (a) độ nâng "cùng nguyên nhân" theo bốn quan hệ giữa hai nút;
  (b) trung bình theo sự kiện của kênh bị ảnh hưởng nhiều nhất ở nút con khoẻ, quanh lúc nút cha bắt đầu lỗi;
  (c) độ lớn hiệu ứng lên nút con (1 hop) và nút cháu (2 hop).
"""
from pathlib import Path
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter

from figstyle import *                       # noqa: F401,F403

REL = [("tree_lift_cp", "#1F2328"), ("phys_lift", "#6E7781"), ("random_lift", "#B8BFC7"), ("far_lift", "#E9ECEF")]
TXT = {
    "en": dict(
        a="Same-cause lift", b="Healthy children after a parent fault", c="Reach of a parent fault",
        ya="lift (log scale)", yb="child feature (z-score)", yc="|effect size| (SD)", xb="steps since parent onset",
        rel=["tree edge", "off-tree neighbour", "random pair", "node > 25 m"],
        hop=["1 hop (child)", "2 hops (grandchild)"]),
    "vi": dict(
        a="Độ nâng cùng nguyên nhân", b="Nút con khoẻ sau lỗi ở nút cha", c="Tầm lan của lỗi nút cha",
        ya="độ nâng (thang log)", yb="đặc trưng nút con (z-score)", yc="|cỡ hiệu ứng| (SD)",
        xb="bước kể từ lúc nút cha lỗi",
        rel=["cạnh cây định tuyến", "lân cận ngoài cây", "cặp ngẫu nhiên", "nút xa > 25 m"],
        hop=["1 hop (nút con)", "2 hop (nút cháu)"]),
}


def spread(vals, gap, lo, hi):
    """Dịch các nhãn theo trục dọc sao cho cách nhau >= gap (giữ thứ tự), trong [lo, hi]."""
    order = np.argsort(vals)
    pos = np.array(vals, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    over = pos[-1] - hi
    if over > 0:
        pos -= over
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    out = np.empty_like(pos)
    out[order] = np.clip(pos, lo, hi)
    return out


def draw(lang):
    T = TXT[lang]
    lift, trig, reach = load_json("a1_lift.json"), load_json("a7_triggered.json"), load_json("a8_reach.json")
    P = Page(2.32)
    top, h = 0.36, 1.46
    # ---- (a) độ nâng --------------------------------------------------------------
    ax = P.ax(0.46, top, 1.34, h)
    w = 0.2
    for k, (key, col) in enumerate(REL):
        vals = [lift[c][key] for c in CAUSES]
        ax.bar(np.arange(5) + (k - 1.5) * w, vals, width=w * 0.92, color=col, lw=0.4 if k == 3 else 0,
               ec=SPINE if k == 3 else "none", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 60)
    ax.axhline(1, color=FAINT, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)
    ax.set_yticks([1, 10])
    ax.set_yticklabels(["1", "10"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(5))
    ax.set_xticklabels([ABBR[c] for c in CAUSES])
    ax.set_ylabel(T["ya"])
    ax.set_xlim(-0.55, 4.55)
    style(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    P.title(0.04, 0.13, "(a)", T["a"])
    P.chips(0.52, top + h + 0.30, [(T["rel"][0], REL[0][1]), (T["rel"][1], REL[1][1])], kind="sq", size=0.08, gap=0.10)
    P.chips(0.52, top + h + 0.45, [(T["rel"][2], REL[2][1], None), (T["rel"][3], REL[3][1])], kind="sq", size=0.08, gap=0.10)
    # ---- (b) trung bình theo sự kiện ---------------------------------------------------
    bx = P.ax(2.22, top, 1.22, h)
    lags = np.array(trig["lags"])
    for c in CAUSES:
        m = np.array(trig[c]["mean"])
        se = np.array(trig[c]["se"])
        bx.fill_between(lags, m - 1.96 * se, m + 1.96 * se, color=CCOL[c], alpha=0.16, lw=0, zorder=2)
        bx.plot(lags, m, color=CCOL[c], lw=1.15, zorder=3)
    bx.axvline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    bx.axhline(0, color=FAINT, lw=0.5, zorder=1)
    bx.set_xlim(-12, 36)
    bx.set_ylim(-1.75, 1.75)
    bx.set_yticks([-1, 0, 1])
    bx.set_xticks([0, 12, 24, 36])
    bx.set_xlabel(T["xb"], labelpad=2)
    bx.set_ylabel(T["yb"], labelpad=2)
    style(bx, grid="y")
    ends = [trig[c]["mean"][-1] for c in CAUSES]
    ys = spread(ends, 0.22, -1.6, 1.6)
    for c, e, y in zip(CAUSES, ends, ys):
        bx.plot([36, 37.6], [e, y], color=CCOL[c], lw=0.6, clip_on=False, zorder=2)          # đường dẫn tới nhãn
        bx.text(38.0, y, ABBR[c], color=dark(CCOL[c], 0.15), fontsize=FS["small"], fontweight="bold", va="center",
                ha="left", clip_on=False)
    P.title(1.86, 0.13, "(b)", T["b"])
    # ---- (c) tầm ảnh hưởng ---------------------------------------------------------------
    cx = P.ax(4.20, top, 0.90, h)
    x0 = np.arange(5)
    one = [abs(reach[c]["1"][0]) for c in CAUSES]
    two = [abs(reach[c]["2"][0]) for c in CAUSES]
    cx.bar(x0 - 0.19, one, width=0.35, color=[CCOL[c] for c in CAUSES], zorder=3)
    cx.bar(x0 + 0.19, two, width=0.35, color=[mix(CCOL[c], 0.55) for c in CAUSES], zorder=3)
    cx.set_xticks(x0)
    cx.set_xticklabels([ABBR[c] for c in CAUSES], fontsize=FS["tick"] - 0.3)
    cx.set_ylabel(T["yc"])
    cx.set_ylim(0, 1.12)
    cx.set_yticks([0, 0.5, 1])
    cx.set_yticklabels(["0", "0.5", "1"])
    cx.set_xlim(-0.6, 4.6)
    style(cx, grid="y")
    cx.tick_params(axis="x", length=0)
    P.title(3.80, 0.13, "(c)", T["c"])
    P.chips(4.24, top + h + 0.30, [(T["hop"][0], "#6E7781")], kind="sq", size=0.08)
    P.chips(4.24, top + h + 0.45, [(T["hop"][1], mix("#6E7781", 0.55))], kind="sq", size=0.08)
    return P


if __name__ == "__main__":
    for lg in parse_langs():
        P = draw(lg)
        bad = audit(P.fig, f"F04/{lg}")
        P.save("F04_propagation", lg)
        print(f"F04_propagation [{lg}] xong, {bad} cảnh báo bố cục, cao {P.H:.2f} in")
