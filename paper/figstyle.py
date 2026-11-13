"""Kiểu chung và công cụ bố cục cho các hình sinh bằng mã của bài CERES (bản v2, 2026-11-04).

Thay `figlib.py` (kiểu cũ, vẫn giữ cho các script đã bỏ). Bốn nguyên tắc:

1. Mọi hình rộng đúng bề rộng vùng chữ của lớp sn-jnl (372 pt = 5,147 in), chèn bằng `width=\\textwidth`,
   nên cỡ chữ trong hình bằng cỡ chữ khi in (chân chữ nhỏ nhất 5 pt).
2. Bố cục đặt tay theo inch (`Page.ax`), không dùng `tight_layout`/`bbox_inches='tight'`, nên không có chữ
   đè nhau do bố cục tự động. Lớp phủ `Page.ov` có toạ độ inch (gốc ở góc trên trái) để vẽ tiêu đề, chú giải.
3. `audit(fig)` kiểm tra chữ đè chữ và chữ tràn khỏi hình trước khi lưu; script in cảnh báo nếu có.
4. Mỗi hình xuất hai bản: `figures/en/<tên>.pdf` và `figures/vi/<tên>.pdf` (chữ khác nhau, hình giống nhau).
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ------------------------------------------------------------------ đường dẫn
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
HERE = os.path.dirname(os.path.abspath(__file__))
ANA = os.path.join(HERE, "analysis_out") + "/"
FIGS = os.path.join(HERE, "figures")
TW = 372.0 / 72.27                      # bề rộng vùng chữ (in) của sn-jnl
LANGS = ("en", "vi")

# ------------------------------------------------------------------ phông
# DejaVu Sans Condensed (nếu máy có) cho nhãn dày; không có thì dùng DejaVu Sans thường.
for _f in ("DejaVuSansCondensed.ttf", "DejaVuSansCondensed-Bold.ttf", "DejaVuSansCondensed-Oblique.ttf"):
    _p = "/usr/share/fonts/truetype/dejavu/" + _f
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)

# ------------------------------------------------------------------ bảng màu (khớp các hình vẽ tay trong bài)
INK, MUTED, FAINT, GRID, SPINE = "#1F2328", "#57606A", "#8C959F", "#E4E7EB", "#7B848E"
CAUSES = ["congestion_burst", "interference", "link_degradation", "node_failure", "battery_drain"]
ABBR = {"normal": "N", "congestion_burst": "CB", "interference": "INT", "link_degradation": "LD",
        "node_failure": "NF", "battery_drain": "BD"}
CCOL = {"normal": "#BDBDBD", "congestion_burst": "#E69F00", "interference": "#CC79A7",
        "link_degradation": "#009E73", "node_failure": "#D55E00", "battery_drain": "#0072B2"}
STATES = ["normal"] + CAUSES            # thứ tự lớp của mô hình
VIEWS = ["routing", "link", "traffic", "energy", "environment"]
VCOL = {"routing": "#4E79A7", "link": "#59A14F", "traffic": "#F28E2B", "energy": "#B07AA1",
        "environment": "#8C6D46"}
MODEL_COL = {"CERES": "#B2182B", "Graph WaveNet": "#0072B2", "STGCN": "#56B4E9", "MS-TCN": "#7F7F7F",
             "HGB": "#C9C9C9", "Kaplan": "#333333", "DeepHit": "#8A8A8A"}


def mix(c: str, f: float, to=(1.0, 1.0, 1.0)) -> tuple:
    """Pha màu `c` với màu `to` theo tỉ lệ f (0 = c, 1 = to)."""
    r = np.array(mpl.colors.to_rgb(c))
    return tuple(r * (1 - f) + np.array(to) * f)


def dark(c: str, f: float = 0.35) -> tuple:
    return mix(c, f, (0, 0, 0))


def text_on(c) -> str:
    """Chữ trắng hay đen cho dễ đọc trên nền `c`."""
    r, g, b = mpl.colors.to_rgb(c)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.50 else INK


def num(v: float, nd: int = 2, sign: bool = False) -> str:
    """Số có dấu trừ đúng (U+2212); không bao giờ cho "−0,00"."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if round(abs(v), nd) == 0:
        return f"{0:.{nd}f}"
    s = f"{abs(v):.{nd}f}"
    return ("−" if v < 0 else ("+" if sign else "")) + s


# ------------------------------------------------------------------ cỡ chữ (pt, bằng cỡ in)
FS = dict(base=6.6, tick=6.2, label=6.6, title=7.4, small=5.8, tiny=5.0, cell=6.2)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.stretch": "condensed", "font.size": FS["base"],
    "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
    "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "legend.fontsize": FS["small"], "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": SPINE, "axes.linewidth": 0.55, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.minor.width": 0.35, "ytick.minor.width": 0.35, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0,
    "lines.linewidth": 1.0, "lines.solid_capstyle": "round", "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
})


class Page:
    """Một hình rộng TW in, cao `height` in. Toạ độ (x, y) là inch tính từ góc TRÊN-TRÁI."""

    def __init__(self, height: float):
        self.H = height
        self.fig = plt.figure(figsize=(TW, height))
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=100)       # lớp phủ: 1 đơn vị = 1 in
        self.ov.set_xlim(0, TW)
        self.ov.set_ylim(height, 0)
        self.ov.axis("off")
        self.ov.patch.set_alpha(0)

    # -- trục dữ liệu ----------------------------------------------------------------
    def ax(self, x: float, y: float, w: float, h: float, **kw):
        return self.fig.add_axes([x / TW, 1 - (y + h) / self.H, w / TW, h / self.H], **kw)

    # -- chữ trên lớp phủ ------------------------------------------------------------
    def _renderer(self):
        return self.fig.canvas.get_renderer()

    def width_of(self, t) -> float:
        bb = t.get_window_extent(self._renderer())
        return bb.width / self.fig.dpi

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS["small"])
        kw.setdefault("va", "center")
        return self.ov.text(x, y, s, **kw)

    def title(self, x, y, tag: str, s: str):
        """"(a)" đậm + tiêu đề thường, đặt tại (x, y) (y là tâm dòng)."""
        t1 = self.ov.text(x, y, tag, fontsize=FS["title"], fontweight="bold", va="center", ha="left")
        w = self.width_of(t1)
        t2 = self.ov.text(x + w + 0.045, y, s, fontsize=FS["title"], fontweight="normal", va="center", ha="left")
        return t1, t2

    # -- chú giải thủ công theo hàng ---------------------------------------------------
    def chips(self, x, y, items, kind="sq", fs=None, size=0.075, gap=0.11, tgap=0.04, ha="left", color_text=INK):
        """Vẽ một hàng chú giải. items = [(nhãn, màu[, hatch/kiểu])...]. ha="left": bắt đầu tại x; "right": kết thúc tại x.
        Trả về (x_đầu, x_cuối)."""
        fs = fs or FS["small"]
        probes, total = [], 0.0
        for it in items:                                            # đo trước để biết tổng bề rộng
            t = self.ov.text(0, y, it[0], fontsize=fs, va="center", ha="left", color=color_text)
            w = self.width_of(t)
            t.remove()
            sw = size * 2.2 if kind == "line" else size
            probes.append((sw, w))
            total += sw + tgap + w
        total += gap * (len(items) - 1)
        x0 = x if ha == "left" else x - total
        cx = x0
        for it, (sw, w) in zip(items, probes):
            label, col = it[0], it[1]
            style = it[2] if len(it) > 2 else None
            if kind == "sq":
                self.ov.add_patch(Rectangle((cx, y - size / 2), size, size, fc=col, ec="none" if not style else "white",
                                            hatch=style, lw=0.0, zorder=5))
            elif kind == "circle":
                self.ov.plot([cx + size / 2], [y], "o", ms=size * 72 * 0.95, mfc=col, mec="white", mew=0.4, zorder=5)
            elif kind == "line":
                self.ov.plot([cx, cx + sw], [y, y], color=col, lw=1.3, ls=style or "-", solid_capstyle="butt", zorder=5)
            self.ov.text(cx + sw + tgap, y, label, fontsize=fs, va="center", ha="left", color=color_text)
            cx += sw + tgap + w + gap
        return x0, cx - gap

    def save(self, name: str, lang: str):
        if lang == "vi":
            localize_vi(self.fig)
        out = os.path.join(FIGS, lang)
        os.makedirs(out, exist_ok=True)
        self.fig.savefig(os.path.join(out, name + ".pdf"))
        plt.close(self.fig)


# ------------------------------------------------------------------ kiểu trục
def style(ax, grid="y", bottom=True, left=True):
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(axis="both", which="major", labelsize=FS["tick"])
    ax.tick_params(axis="x", bottom=bottom, labelbottom=bottom)
    ax.tick_params(axis="y", left=left, labelleft=left)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45, zorder=0)
    ax.set_axisbelow(True)


def hide_axes(ax):
    ax.set_axis_off()


def runs(seq):
    """Chuỗi nguyên -> [(giá_trị, bắt_đầu, kết_thúc_không_gồm)]."""
    out, start = [], 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            out.append((seq[start], start, i))
            start = i
    return out


# ------------------------------------------------------------------ dấu thập phân của bản tiếng Việt
_DEC = re.compile(r"(?<=\d)\.(?=\d)")


def localize_vi(fig):
    """Bản `vi`: đổi dấu chấm thập phân thành dấu phẩy (như chữ của bài) trong mọi chữ và nhãn tick."""
    from matplotlib.ticker import FixedFormatter, FixedLocator
    fig.canvas.draw()
    for ax in fig.axes:
        for t in ax.texts:
            t.set_text(_DEC.sub(",", t.get_text()))
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            locs = axis.get_majorticklocs()
            labs = list(axis.major.formatter.format_ticks(locs))
            new = [_DEC.sub(",", l) for l in labs]
            if new != labs:
                axis.set_major_locator(FixedLocator(locs))
                axis.set_major_formatter(FixedFormatter(new))


# ------------------------------------------------------------------ kiểm tra bố cục
def _texts(fig):
    """Mọi Text hiển thị của hình (kể cả nhãn tick, tiêu đề, chú giải)."""
    items = []
    for ax in fig.axes:
        for t in ax.texts:
            items.append((t, "text"))
        leg0 = ax.get_legend()
        if leg0 is not None:
            for t in leg0.get_texts():
                items.append((t, "legend"))
        if not ax.axison:                                # trục đã tắt: không có nhãn tick/trục
            continue
        names = [(ax.title, "title"), (ax._left_title, "ltitle"), (ax._right_title, "rtitle"),
                 (ax.xaxis.label, "xlabel"), (ax.yaxis.label, "ylabel")]
        for t, kind in names:
            items.append((t, kind))
        for axis, kind, lim in ((ax.xaxis, "xtick", ax.get_xlim()), (ax.yaxis, "ytick", ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            span = hi - lo
            locs = axis.get_majorticklocs()
            for loc, t in zip(locs, axis.get_majorticklabels()):
                if lo - 1e-9 * span <= loc <= hi + 1e-9 * span and t.get_visible():   # chỉ tick nằm trong khung
                    items.append((t, kind))
    for t in fig.texts:
        items.append((t, "figtext"))
    return items


def audit(fig, name="", tol=0.02):
    """In cảnh báo khi hai chữ chồng nhau (> tol diện tích chữ nhỏ hơn) hoặc chữ tràn khỏi hình. Trả số lỗi."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches() * fig.dpi
    boxes = []
    for t, kind in _texts(fig):
        s = t.get_text()
        if not t.get_visible() or not s.strip():
            continue
        bb = t.get_window_extent(r)
        if bb.width < 1 or bb.height < 1:
            continue
        diag = (t.get_rotation() % 90) > 1e-6                # chữ xoay chéo: hộp bao trục-song-song chồng nhau là bình thường
        boxes.append((bb, s.replace("\n", " ")[:30], kind, diag))
    bad = 0
    for bb, s, kind, _ in boxes:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            print(f"  [!] {name}: chữ tràn khỏi hình: '{s}' ({kind})")
            bad += 1
    for (b1, s1, k1, d1), (b2, s2, k2, d2) in itertools.combinations(boxes, 2):
        if d1 and d2:
            continue
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > 0.6 and iy > 0.6:
            small = min(b1.width * b1.height, b2.width * b2.height)
            if ix * iy > tol * small:
                print(f"  [!] {name}: chữ chồng nhau: '{s1}' ({k1}) x '{s2}' ({k2})")
                bad += 1
    return bad


def load_json(name):
    return json.load(open(ANA + name))


def parse_langs(argv=None):
    """`python script.py` -> cả en và vi; `python script.py vi` -> chỉ vi."""
    argv = sys.argv[1:] if argv is None else argv
    sel = [a for a in argv if a in LANGS]
    return tuple(sel) if sel else LANGS
