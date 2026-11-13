"""F01 — Bài toán, minh hoạ trên MỘT đợt thật của khối kiểm thử B (bản v2, 2026-11-04).

Chạy:  python f01_example.py [en|vi]      (cần GPU; mặc định xuất cả hai ngôn ngữ)
Ra:    paper/figures/en/F01_example.pdf, paper/figures/vi/F01_example.pdf

Bố cục (rộng đúng một vùng chữ):
  (a) cây định tuyến tại bước thứ ba của đợt, xếp theo tầng (sink ở gốc), tô theo trạng thái thật;
  (b) bốn view mạng của nút đang xét;
  (c) trạng thái thật, đợt giải mã và xác suất trạng thái theo bước của CERES;
  (d) đường cong thời gian còn lại dự đoán ở ba tuổi của đợt.
Đợt được rút ngẫu nhiên có hạt giống (RANDOM_SEED), không chọn theo chất lượng dự đoán.
"""
import json
import random

import torch
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter
import matplotlib.patheffects as pe

from pathlib import Path
from figstyle import *                       # noqa: F401,F403  (Page, palette, audit, ...)
from configs import config as C
from data.dataset import WindowData, Normalizer
from decode.episodes import decode
from models.losses import survival_curve
from predict import load_model
import report as R

DEVICE, MODEL_NAME = "cuda", "reg_r1_wd"
RANDOM_SEED = 7
PRE, POST = 50, 40                           # bước trước / sau đợt thật
SNAP = 3                                     # lấy ảnh chụp cây ở bước thứ 3 của đợt (t0 + SNAP)
AGES = (2, 10, 20)
AGE_COL = {2: "#A99ED3", 10: "#6A4FA6", 20: "#2B1A66"}      # dãy tím, tránh trùng bảng màu nguyên nhân

# kích thước các khối (in); chiều cao hình suy ra từ đây để vừa vùng chữ (7,66 in) cùng chú thích
TREE_H, SH, SG, PROB_H, D_H, BAR_H = 0.96, 0.33, 0.05, 0.60, 0.66, 0.085


def layout_y():
    y0 = 0.24 + TREE_H + 0.20                  # hàng tiêu đề (b)
    top = y0 + 0.15                            # đỉnh dải đầu tiên
    yc0 = top + 4 * (SH + SG) + 0.04           # hàng tiêu đề (c)
    ytr = yc0 + 0.17                           # dải "thật"
    yp = ytr + 2 * BAR_H + 0.09                # biểu đồ xác suất
    yd0 = yp + PROB_H + 0.42                   # hàng tiêu đề (d)
    return y0, top, yc0, ytr, yp, yd0, yd0 + 0.17 + D_H + 0.34


TXT = {
    "en": dict(
        a="Routing tree at the third step of the episode",
        b="Four network views of the examined node",
        c="State probabilities per step and decoded episode",
        d="Predicted remaining time at three ages of the episode",
        views=dict(routing=("routing", "hops to sink"), link=("link", "RSSI (dBm)"),
                   traffic=("traffic", "generated packets"), energy=("energy", "idle energy (J)")),
        noroute="no route", noroute_tick="no route", sink="sink", examined="examined node", noroute_box="no route",
        xlab="steps relative to episode onset", true="true", decoded="decoded", prob="P(state)",
        dxlab="remaining time h (steps)", dylab=r"$P(T_{\mathrm{rem}}>h)$",
        age=lambda a: f"age {a} steps", truerem="true remaining time", normal="normal"),
    "vi": dict(
        a="Cây định tuyến ở bước thứ ba của đợt",
        b="Bốn view mạng của nút đang xét",
        c="Xác suất trạng thái theo bước và đợt giải mã",
        d="Thời gian còn lại dự đoán ở ba tuổi của đợt",
        views=dict(routing=("routing", "số hop tới sink"), link=("link", "RSSI (dBm)"),
                   traffic=("traffic", "gói tin sinh ra"), energy=("energy", "năng lượng rỗi (J)")),
        noroute="không có tuyến", noroute_tick="không tuyến", sink="sink", examined="nút đang xét", noroute_box="không có tuyến",
        xlab="số bước kể từ lúc đợt bắt đầu", true="thật", decoded="giải mã", prob="P(trạng thái)",
        dxlab="thời gian còn lại h (bước)", dylab=r"$P(T_{\mathrm{rem}}>h)$",
        age=lambda a: f"tuổi {a} bước", truerem="thời gian còn lại thật", normal="bình thường"),
}


# ============================================================ 1. dữ liệu
def compute():
    model, cfg = load_model(MODEL_NAME, DEVICE)
    model.eval()
    data = WindowData("B", context=model.receptive_field, out_steps=C.OUT_STEPS, device=DEVICE,
                      norm_net=Normalizer(cfg["norm_net"]), norm_env=Normalizer(cfg["norm_env"]))
    trB = R.Truth("B")
    te = R.part_steps(trB, "test")
    ep = trB.episodes
    ep = ep[(ep.t0 > te[0] + 400) & (ep.t1 < te[-1] - 400)
            & ep.cause.isin(["node_failure", "link_degradation", "interference"])
            & ((ep.t1 - ep.t0 + 1).between(20, 40)) & (~ep.censored)].reset_index(drop=True)
    row = ep.iloc[random.Random(RANDOM_SEED).randrange(len(ep))]
    n, t0, t1, cause = int(row.node_id) - 1, int(row.t0), int(row.t1), row.cause
    elen = t1 - t0 + 1
    a, L = t0 - PRE, elen + PRE + POST
    with torch.no_grad():
        b = data.batch([a], length=L)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(b["x_net"], b["x_env"], b["parent"])
    prob = torch.softmax(out["state"].float(), -1)[0, :, n].cpu().numpy()          # (L, 6)
    haz = out["hazard"][0, :, n].float().cpu()
    x = np.load(REPO + "/cache/B/x_net.npy", mmap_mode="r")
    cols = [c for v in C.VIEWS.values() for c in v]
    feat = lambda nm: np.asarray(x[a:a + L, n, cols.index(nm)]).astype(float)
    series = dict(routing=feat("hop_count_to_sink"), link=feat("rssi_dbm"),
                  traffic=feat("generated_packets"), energy=feat("energy_idle_j"))
    dec = json.load(open(REPO + "/results/reg_r1_wd/report.json"))["decoder"]
    decoded = decode(prob.argmax(1)[:, None], t_offset=a, gap=dec["gap"], min_len=dec["min_len"])
    decoded = decoded[decoded.node_id == 1].copy()
    parent = np.load(REPO + "/cache/B/parent.npy").astype(int)
    tm = min(t0 + SNAP, len(parent) - 1)
    # dự đoán thời gian còn lại: S(h) = sum_c p(c | bất thường) S_c(h), tại tuổi `age` của đợt
    edges = np.asarray(C.HAZARD_EDGES, float)
    surv = {}
    for age in AGES:
        i = PRE + age - 1
        p = prob[i, 1:].copy()
        p /= p.sum()
        sc = survival_curve(haz[i]).numpy()                                         # (5, K)
        surv[age] = ((sc * p[:, None]).sum(0)[:len(edges)], t1 - (t0 + age - 1) + 1)
    return dict(n=n, t0=t0, t1=t1, cause=cause, elen=elen, L=L, a=a, prob=prob, series=series, decoded=decoded,
                parent_tm=parent[tm], state_tm=np.asarray(trB.y[tm]).astype(int), truth_seq=np.asarray(trB.y[a:a + L, n]).astype(int),
                edges=edges, surv=surv)


# ============================================================ 2. cây định tuyến
def build_forest(p):
    """p[i] = nút cha của nút (i+1): 0 = sink, 1..40 = nút, <0 = không có tuyến."""
    kids = {v: [] for v in range(41)}
    detached = []
    for i, q in enumerate(p):
        (kids[q].append(i + 1) if q >= 0 else detached.append(i + 1))
    return kids, detached


def layout_tree(root, kids, depth0, x0):
    pos, nx = {}, [x0]

    def rec(v, d):
        ch = kids.get(v, [])
        if not ch:
            pos[v] = (nx[0], d)
            nx[0] += 1
            return
        for k in ch:
            rec(k, d + 1)
        xs = [pos[k][0] for k in ch]
        pos[v] = ((min(xs) + max(xs)) / 2, d)

    rec(root, depth0)
    return pos, nx[0]


def draw_tree(ax, D, T):
    p, st, target = D["parent_tm"], D["state_tm"], D["n"] + 1
    kids, detached = build_forest(p)
    pos, nx = layout_tree(0, kids, 0, 0.0)
    gap_x = nx + 0.9
    nr_x0 = gap_x
    for r in detached:
        sub, nx2 = layout_tree(r, kids, 1, gap_x)
        pos.update(sub)
        gap_x = nx2
    parent_of = {c: q for q in range(41) for c in kids[q]}
    # tập nhấn mạnh: đường lên sink và cây con của nút đang xét
    path, v = set(), target
    while v in parent_of:
        path.add(v)
        v = parent_of[v]
    sub, stack = set(), [target]
    while stack:
        v = stack.pop()
        sub.add(v)
        stack += kids.get(v, [])

    def edge(c, q, col, lw, z):
        (xc, yc), (xp, yp) = pos[c], pos[q]
        ym = yp + 0.5 * (yc - yp)
        ax.plot([xc, xc, xp, xp], [yc, ym, ym, yp], color=col, lw=lw, solid_joinstyle="round", zorder=z)

    for c, q in parent_of.items():
        if c in path or (c in sub and c != target):
            continue
        edge(c, q, "#C3C9D0", 0.6, 1)
    for c, q in parent_of.items():
        if c in sub and c != target:
            edge(c, q, mix(CCOL["node_failure"], 0.1, (0, 0, 0)), 0.9, 2)
    for c in path:
        edge(c, parent_of[c], INK, 1.15, 2.5)
    # nút
    dia = 9.6
    for v, (x, d) in pos.items():
        if v == 0:
            ax.plot([x], [d], "s", ms=dia * 0.92, mfc=INK, mec="white", mew=0.5, zorder=4)
            continue
        col = CCOL[STATES[st[v - 1]]]
        ax.plot([x], [d], "o", ms=dia, mfc=col, mec="white", mew=0.5, zorder=4)
        ax.text(x, d, str(v), ha="center", va="center", fontsize=4.1 if v != target else 4.5,
                fontweight="bold" if v == target else "normal", color=text_on(col), zorder=5)
    xt, dt = pos[target]
    ax.plot([xt], [dt], "o", ms=dia + 5.4, mfc="none", mec=INK, mew=1.1, zorder=6)
    # nhãn sink và hộp "không có tuyến"
    xs0, ds0 = pos[0]
    ax.text(xs0 + 0.62, ds0, T["sink"], fontsize=FS["small"], va="center", ha="left", color=INK)
    if detached:
        xa = min(pos[r][0] for r in detached) - 0.62
        xb = max(pos[r][0] for r in detached) + 0.62
        ax.add_patch(FancyBboxPatch((xa, 0.62), xb - xa, 0.76, boxstyle="round,pad=0,rounding_size=0.25", fc="none",
                                    ec=FAINT, lw=0.6, ls=(0, (3, 2)), zorder=1))
        ax.text((xa + xb) / 2, 1.58, T["noroute_box"], fontsize=FS["small"], ha="center", va="top", color=MUTED)
    maxd = max(d for _, d in pos.values())
    ax.set_xlim(-0.75, gap_x - 0.15)
    ax.set_ylim(maxd + 0.42, -0.45)
    ax.axis("off")
    return gap_x


# ============================================================ 3. vẽ hình
def draw(D, lang):
    T = TXT[lang]
    ev_col = CCOL[D["cause"]]
    L, elen = D["L"], D["elen"]
    xrel = np.arange(L) - PRE
    xlim = (-PRE, elen + POST)
    y0, top, yc0, ytr, yp, yd0, H = layout_y()
    P = Page(H)
    W = TW
    AXL, AXW = 1.20, W - 1.20 - 0.10           # trái và rộng của các trục theo thời gian

    # ---- (a) cây ---------------------------------------------------------------
    P.title(0.04, 0.12, "(a)", T["a"])
    ax_t = P.ax(0.06, 0.24, W - 0.12, TREE_H)
    draw_tree(ax_t, D, T)
    # chú giải nằm trên hàng của sink (vùng trống, phía trên đường nối): trái = trạng thái, phải = nút đang xét
    P.chips(0.10, 0.31, [(ABBR[s_], CCOL[s_]) for s_ in STATES], kind="circle", size=0.085, gap=0.10)
    P.ov.plot([3.05], [0.31], "o", ms=8.4, mfc="none", mec=INK, mew=1.0, zorder=6)
    P.text(3.14, 0.31, T["examined"], fontsize=FS["small"], ha="left")

    # ---- (b) bốn view -----------------------------------------------------------
    P.title(0.04, y0, "(b)", T["b"])
    sh, sg = SH, SG
    axs = []
    for i, key in enumerate(("routing", "link", "traffic", "energy")):
        ax = P.ax(AXL, top + i * (sh + sg), AXW, sh)
        axs.append(ax)
        v = D["series"][key]
        col = VCOL[key]
        if key == "routing":
            ax.step(xrel, v, where="post", color=col, lw=1.0)
            ax.set_ylim(-1.7, 1.7)
            ax.yaxis.set_major_locator(FixedLocator([-1, 1]))
            ax.set_yticklabels([T["noroute_tick"], "1"])
        else:
            ax.plot(xrel, v, color=col, lw=0.95)
            ax.yaxis.set_major_locator(MaxNLocator(2, min_n_ticks=2))
            lo, hi = np.nanmin(v), np.nanmax(v)
            ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_xlim(*xlim)
        style(ax, grid="y", bottom=False)
        ax.tick_params(axis="x", length=0)
        ax.axvspan(0, elen, color=ev_col, alpha=0.13, lw=0, zorder=0)
        for xv in (0, elen):
            ax.axvline(xv, color=ev_col, lw=0.7, ls=(0, (3, 2)), zorder=1)
        nm, ft = T["views"][key]
        yc = top + i * (sh + sg) + sh / 2
        P.text(0.04, yc - 0.075, nm, fontsize=FS["small"] + 0.4, fontweight="bold", color=dark(col, 0.25), ha="left")
        P.text(0.04, yc + 0.075, ft, fontsize=FS["small"] - 0.2, color=MUTED, ha="left")
    # ---- (c) trạng thái thật, đợt giải mã, xác suất -----------------------------------
    P.title(0.04, yc0, "(c)", T["c"])
    P.chips(W - 0.06, yc0, [(ABBR[s], CCOL[s]) for s in STATES], kind="sq", size=0.075, gap=0.09, ha="right",
            fs=FS["small"])
    bar_h = BAR_H
    tr_ax = P.ax(AXL, ytr, AXW, bar_h)
    dc_ax = P.ax(AXL, ytr + bar_h + 0.03, AXW, bar_h)
    for axx, lab in ((tr_ax, T["true"]), (dc_ax, T["decoded"])):
        axx.set_xlim(*xlim)
        axx.set_ylim(0, 1)
        axx.axis("off")
        axx.add_patch(Rectangle((xlim[0], 0), xlim[1] - xlim[0], 1, fc="#F0F2F4", ec="none", zorder=0))
    P.text(AXL - 0.06, ytr + bar_h / 2, T["true"], ha="right", color=MUTED)
    P.text(AXL - 0.06, ytr + bar_h + 0.03 + bar_h / 2, T["decoded"], ha="right", color=MUTED)
    for val, s, e in runs(list(D["truth_seq"])):
        if val > 0:
            tr_ax.add_patch(Rectangle((s - PRE, 0), e - s, 1, fc=CCOL[STATES[val]], ec="none", zorder=2))
    for _, r in D["decoded"].iterrows():
        dc_ax.add_patch(Rectangle((int(r.t0) - D["t0"], 0), int(r.t1) + 1 - int(r.t0), 1, fc=CCOL[r.cause], ec="none", zorder=2))
    pp = P.ax(AXL, yp, AXW, PROB_H)
    pp.stackplot(xrel, *D["prob"].T, colors=[CCOL[s] for s in STATES], step="post", lw=0, alpha=0.95, zorder=2)
    pp.axvspan(0, elen, color="none", ec=ev_col, lw=0)
    for xv in (0, elen):
        pp.axvline(xv, color=ev_col, lw=0.7, ls=(0, (3, 2)), zorder=3)
    pp.set_xlim(*xlim)
    pp.set_ylim(0, 1)
    pp.set_yticks([0, 0.5, 1])
    pp.set_yticklabels(["0", "0.5", "1"])
    pp.set_ylabel(T["prob"], fontsize=FS["label"] - 0.4, labelpad=2)
    pp.xaxis.set_major_locator(FixedLocator(list(range(-50, 70, 10))))
    pp.set_xlabel(T["xlab"], fontsize=FS["label"], labelpad=2)
    style(pp, grid=None)
    pp.set_axisbelow(False)
    # ---- (d) thời gian còn lại ------------------------------------------------------
    P.title(0.04, yd0, "(d)", T["d"])
    dw = 2.62
    ad = P.ax(AXL, yd0 + 0.17, dw, D_H)
    edges = D["edges"]
    for age in AGES:
        s, true_rem = D["surv"][age]
        ad.plot(edges, s, color=AGE_COL[age], lw=1.3, marker="o", ms=2.1, mec="white", mew=0.3, zorder=3, clip_on=False)
        ad.plot([true_rem], [0], marker="^", ms=4.3, mfc=AGE_COL[age], mec="white", mew=0.5, clip_on=False, zorder=6)
    ad.set_xscale("log")
    ad.set_xlim(1, 72)
    ad.set_ylim(0, 1.04)
    ad.set_xticks([1, 2, 4, 8, 16, 32, 72])
    ad.set_xticklabels(["1", "2", "4", "8", "16", "32", "72"])
    ad.xaxis.set_minor_locator(FixedLocator([3, 6, 12, 24, 48]))
    ad.xaxis.set_minor_formatter(NullFormatter())
    ad.set_yticks([0, 0.5, 1])
    ad.set_yticklabels(["0", "0.5", "1"])
    ad.set_xlabel(T["dxlab"], fontsize=FS["label"], labelpad=2)
    ad.set_ylabel(T["dylab"], fontsize=FS["label"], labelpad=2)
    style(ad, grid="y")
    # chú giải (d) ở bên phải trục
    lx, ly = AXL + dw + 0.16, yd0 + 0.28
    for k, age in enumerate(AGES):
        P.ov.plot([lx, lx + 0.2], [ly + k * 0.15] * 2, color=AGE_COL[age], lw=1.4, solid_capstyle="butt")
        P.ov.plot([lx + 0.1], [ly + k * 0.15], "o", ms=2.1, mfc=AGE_COL[age], mec="white", mew=0.3)
        P.text(lx + 0.27, ly + k * 0.15, T["age"](age), ha="left")
    P.ov.plot([lx + 0.1], [ly + 3 * 0.15 + 0.06], "^", ms=4.3, mfc=MUTED, mec="white", mew=0.5)
    P.text(lx + 0.27, ly + 3 * 0.15 + 0.06, T["truerem"], ha="left", color=MUTED)
    return P


if __name__ == "__main__":
    langs = parse_langs()
    D = compute()
    print(f"nút N{D['n'] + 1}, {D['cause']}, t0={D['t0']}, độ dài {D['elen']} bước; giải mã:",
          D["decoded"][["cause", "t0", "t1"]].to_dict("records"))
    for lg in langs:
        P = draw(D, lg)
        bad = audit(P.fig, f"F01/{lg}")
        P.save("F01_example", lg)
        print(f"F01_example [{lg}] xong, {bad} cảnh báo bố cục, cao {P.H:.2f} in")
