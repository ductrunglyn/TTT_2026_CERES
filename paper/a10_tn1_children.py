"""TN1 (phản biện Ý 1): tác động của một lần bơm lỗi lên các nút con NẰM NGOÀI tập nút được bơm, có đối chứng ghép cặp.

Đơn vị: một lần bơm = (event_id, t0) của cache/A/episodes.parquet; S = tập nút của nó. Chỉ dùng các bước TRAIN của khối A.
  1. Phạm vi gán nút: tỉ lệ cặp nút trong S kề nhau trên cây (cha–con tại t0 − 1) và gần nhau (≤ 25 m), so với 200
     tập ngẫu nhiên cùng cỡ ở cùng bước (hoán vị).
  2. Nút con ngoài S: con trực tiếp (theo cây tại t0 − 1) của một nút trong S, không thuộc S, nhãn bình thường suốt
     [t0 − 12, t0 + 12) (tức không nằm trong sự kiện nào khác lúc đó). Đối chứng: cùng bước, không thuộc S, không là con
     của S, bình thường suốt cửa sổ, nút cha là cảm biến cũng bình thường suốt cửa sổ, cùng số hop và cùng phân vị
     khoảng cách tới cha (nếu không có ai thì chỉ cùng số hop). Kết cục = các chỉ báo vận hành. Hiệu ứng = hiệu
     của hiệu (sau − trước của ứng viên trừ của đối chứng), sau = [t0, t0 + min(12, thời lượng)), trước = [t0 − 12, t0),
     đơn vị độ lệch chuẩn của kênh trên nút–bước bình thường có cha bình thường; khoảng tin cậy 95 % bootstrap theo lần
     bơm. Đối chứng giả: cùng quy trình tại một thời điểm khởi phát giả (dời 36–144 bước trong ngày, S không bị phơi nhiễm).
  3. Mốc phục hồi: với chính các nút bị bơm, bước đầu tiên (sau khi đã lệch) mà mọi chỉ báo vận hành nằm trong k độ lệch
     chuẩn quanh mức nền của nút trong m = 3 bước liên tiếp; so với kết thúc theo nhãn (t1 + 1).
Ra analysis_out/a10_tn1_children.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import TRAIN, split_codes

rng = np.random.default_rng(C.SEED)
PRE, POST, N_PERM, N_BOOT = 12, 12, 200, 2000
y = np.load('cache/A/y.npy').astype(np.int16)
par = np.load('cache/A/parent.npy').astype(np.int16)
x = np.load('cache/A/x_net.npy', mmap_mode='r')
T, N = y.shape
tr = split_codes('A', T) == TRAIN
cols = [c for v in C.VIEWS.values() for c in v]
OUTCOMES = ['mac_retry_count', 'mac_tx_drop_count', 'dropped_transmissions', 'avg_queue_length',
            'network_dropped_source_samples', 'delivered_source_samples', 'mean_sample_age_at_delivery_s',
            'parent_change_flag', 'sink_reachable_flag']
DESCRIPTIVE = ['rssi_dbm', 'rank']                        # các kênh mô tả liên kết con–cha (để đối chiếu với Mục 3.4)
CH = OUTCOMES + DESCRIPTIVE
X = {o: np.asarray(x[:, :, cols.index(o)], dtype=np.float32) for o in CH}
hop = np.asarray(x[:, :, cols.index('hop_count_to_sink')], dtype=np.float32)
meta = pd.read_csv(C.node_metadata_path('A')).sort_values('node_id')
xy = meta[['x_m', 'y_m']].to_numpy()                       # chỉ số = node_id (0 = sink)
D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
NEAR = (D[1:, 1:] <= 25.0) & ~np.eye(N, dtype=bool)

# độ lệch chuẩn tham chiếu: nút–bước train bình thường có cha là cảm biến bình thường
ti, ni = np.nonzero((par >= 1) & tr[:, None])
ok = (y[ti, ni] == 0) & (y[ti, par[ti, ni] - 1] == 0)
SD = {o: float(np.nanstd(X[o][ti[ok], ni[ok]])) for o in CH}
for o in CH:                                               # kênh hằng trên nhóm tham chiếu (vd. sink_reachable_flag)
    if not SD[o] > 0:
        SD[o] = float(np.nanstd(X[o][tr]))
dpar = D[ni[ok] + 1, par[ti[ok], ni[ok]]]
Q_EDGES = np.quantile(dpar, [0.25, 0.5, 0.75])

ep = pd.read_parquet('cache/A/episodes.parquet')
inst = (ep.groupby(['event_id', 't0', 'cause'])
        .agg(nodes=('node_id', lambda s: sorted(set(s))), t1=('t1', 'max')).reset_index())
inst = inst[(inst.t0 >= PRE + 1) & (inst.t0 + POST < T)]
inst = inst[[bool(tr[a - PRE:a + POST].all()) for a in inst.t0]].reset_index(drop=True)
print('lần bơm (train, đủ cửa sổ):', len(inst), inst.groupby('cause').size().to_dict(), flush=True)


def boot_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return dict(mean=float(np.mean(v)) if len(v) else None, lo=None, hi=None, n=int(len(v)))
    bs = rng.choice(v, (N_BOOT, len(v))).mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(v)))


# ---------------------------------------------------------------- 1. phạm vi gán nút: cây và khoảng cách vs hoán vị
def adjacency(t):
    a = np.zeros((N, N), bool)
    p = par[t]
    m = p >= 1
    a[np.flatnonzero(m), p[m] - 1] = True
    return a | a.T


part1 = {}
for c, g in inst[inst.nodes.map(len) >= 2].groupby('cause'):
    obs_tree, obs_near, perm_tree, perm_near = [], [], [], []
    for nodes, t0 in zip(g.nodes, g.t0):
        S = np.asarray(nodes) - 1
        k = len(S)
        A = adjacency(t0 - 1)
        npair = k * (k - 1)
        obs_tree.append(A[np.ix_(S, S)].sum() / npair)
        obs_near.append(NEAR[np.ix_(S, S)].sum() / npair)
        alive = np.flatnonzero(y[t0] != C.IGNORE)
        sub = np.argsort(rng.random((N_PERM, len(alive))), 1)[:, :k]
        sub = alive[sub]
        perm_tree.append(A[sub[:, :, None], sub[:, None, :]].sum((1, 2)) / npair)
        perm_near.append(NEAR[sub[:, :, None], sub[:, None, :]].sum((1, 2)) / npair)
    pt, pn = np.mean(perm_tree, 0), np.mean(perm_near, 0)          # phân phối hoán vị của trung bình theo nguyên nhân
    ot, on = float(np.mean(obs_tree)), float(np.mean(obs_near))
    part1[c] = dict(n_instances=int(len(g)), set_size_median=float(g.nodes.map(len).median()),
                    tree_pair_frac=ot, tree_pair_frac_perm=float(pt.mean()), tree_ratio=ot / max(pt.mean(), 1e-12),
                    tree_p=float((np.sum(pt >= ot) + 1) / (N_PERM + 1)),
                    near_pair_frac=on, near_pair_frac_perm=float(pn.mean()), near_ratio=on / max(pn.mean(), 1e-12),
                    near_p=float((np.sum(pn >= on) + 1) / (N_PERM + 1)))
    print('P1', c, {k: round(v, 4) if isinstance(v, float) else v for k, v in part1[c].items()}, flush=True)


# ---------------------------------------------------------------- 2. nút con ngoài S, đối chứng ghép cặp
def qbin(d):
    return int(np.searchsorted(Q_EDGES, d))


def did_at(S, t0, post):
    """Trả (hiệu ứng theo kênh — trung bình trên ứng viên, số ứng viên, số ghép đúng, đường theo trễ) hoặc None."""
    p = par[t0 - 1]
    win = slice(t0 - PRE, t0 + POST)
    normal = (y[win] == 0).all(0)                                    # (N,) bình thường suốt cửa sổ
    inS = np.zeros(N, bool)
    inS[S] = True
    child_of_S = (p >= 1) & np.isin(p - 1, S)
    cand = np.flatnonzero(child_of_S & ~inS & normal)
    if len(cand) == 0:
        return None
    sensor_par = p >= 1
    par_normal = np.zeros(N, bool)
    par_normal[sensor_par] = normal[p[sensor_par] - 1]
    pool = np.flatnonzero(~inS & ~child_of_S & normal & sensor_par & par_normal)
    h = hop[t0 - 1]
    qb = np.array([qbin(D[n + 1, p[n]]) if p[n] >= 1 else -1 for n in range(N)])
    eff, curves, exact = [], [], 0
    pre_s, post_s = slice(t0 - PRE, t0), slice(t0, t0 + post)
    for cnd in cand:
        ctrl = pool[(h[pool] == h[cnd]) & (qb[pool] == qb[cnd])]
        if len(ctrl):
            exact += 1
        else:
            ctrl = pool[h[pool] == h[cnd]]
        if len(ctrl) == 0:
            continue
        e = {}
        for o in CH:
            v = X[o]
            dc = np.nanmean(v[post_s, cnd]) - np.nanmean(v[pre_s, cnd])
            dk = np.nanmean(np.nanmean(v[post_s][:, ctrl], 0) - np.nanmean(v[pre_s][:, ctrl], 0))
            e[o] = (dc - dk) / SD[o]
            e['raw_' + o] = dc - dk
        eff.append(e)
        curves.append({o: (X[o][win, cnd] - np.nanmean(X[o][win][:, ctrl], 1)) / SD[o] for o in CH})
    if not eff:
        return None
    mean = {k: float(np.nanmean([e[k] for e in eff])) for k in eff[0]}
    curve = {o: np.nanmean([cv[o] for cv in curves], 0) for o in CH}
    return mean, len(eff), exact, curve


part2, placebo, curves_out = {}, {}, {}
for c, g in inst.groupby('cause'):
    effs, peffs, n_cand, n_exact, n_inst, cur = [], [], 0, 0, 0, []
    for nodes, t0, t1 in zip(g.nodes, g.t0, g.t1):
        S = np.asarray(nodes) - 1
        post = int(min(POST, t1 - t0 + 1))
        r = did_at(S, t0, post)
        if r is not None:
            effs.append(r[0]); n_cand += r[1]; n_exact += r[2]; n_inst += 1; cur.append(r[3])
        # đối chứng giả: khởi phát giả trong cùng ngày, S không bị phơi nhiễm quanh đó
        for _ in range(5):
            tp = t0 + int(rng.choice([-1, 1]) * rng.integers(36, 145))
            if tp - PRE < 1 or tp + POST >= T or not tr[tp - PRE:tp + POST].all():
                continue
            if (y[tp - PRE:tp + POST][:, S] != 0).any():
                continue
            rp = did_at(S, tp, post)
            if rp is not None:
                peffs.append(rp[0])
            break
    part2[c] = dict(n_instances_with_candidates=n_inst, n_instances=int(len(g)), n_candidates=n_cand,
                    frac_exact_match=n_exact / max(n_cand, 1),
                    effect_sd={o: boot_ci([e[o] for e in effs]) for o in CH},
                    effect_raw={o: boot_ci([e['raw_' + o] for e in effs]) for o in CH})
    placebo[c] = dict(n=len(peffs), effect_sd={o: boot_ci([e[o] for e in peffs]) for o in CH})
    curves_out[c] = {o: np.nanmean([cv[o] for cv in cur], 0).tolist() for o in CH}
    fmt = lambda d: {o: (round(d[o]['mean'], 3), round(d[o]['lo'], 3) if d[o]['lo'] is not None else None,
                         round(d[o]['hi'], 3) if d[o]['hi'] is not None else None) for o in CH if d[o]['mean'] is not None}
    print('P2', c, n_inst, n_cand, fmt(part2[c]['effect_sd']), flush=True)
    print('PL', c, len(peffs), fmt(placebo[c]['effect_sd']), flush=True)

# ---------------------------------------------------------------- 3. mốc phục hồi theo chỉ báo vận hành
OPS = [o for o in OUTCOMES if o not in ('parent_change_flag', 'sink_reachable_flag')]
mu_n, sd_n = {}, {}
for o in OPS:
    v = X[o].copy()
    base = (y == 0) & tr[:, None]
    v[~base] = np.nan
    mu_n[o], sd_n[o] = np.nanmean(v, 0), np.nanstd(v, 0)


def zmax(t_sl, n):
    z = np.stack([np.abs((X[o][t_sl, n] - mu_n[o][n]) / np.where(sd_n[o][n] > 0, sd_n[o][n], np.nan)) for o in OPS], 1)
    return np.nanmax(np.where(np.isfinite(z), z, 0), 1)


part3 = {}
for k in (2.0, 3.0):
    # tỉ lệ bước bình thường bị coi là lệch (mức báo động giả của định nghĩa)
    tn = np.flatnonzero(tr)[::50]
    fa = float(np.mean([np.mean(zmax(np.array([t]), n) > k) for t in tn[:2000] for n in range(0, N, 4)
                        if y[t, n] == 0]))
    res_k = {'false_deviation_rate_normal_steps': fa}
    for c, g in ep[ep.t0.between(PRE, T - 400)].groupby('cause'):
        g = g.sample(min(3000, len(g)), random_state=C.SEED)
        dev, offs, durs, recs = 0, [], [], []
        for n, t0, t1 in zip(g.node_id.to_numpy() - 1, g.t0, g.t1):
            if not tr[t0:t1 + 200].all():
                continue
            zm = zmax(slice(t0, t1 + 200), n)
            L = t1 - t0 + 1
            first = np.flatnonzero(zm[:L] > k)
            if len(first) == 0:
                continue
            dev += 1
            below = zm <= k
            run = np.convolve(below.astype(int), np.ones(3, int), 'valid') == 3
            idx = np.flatnonzero(run[first[0]:])
            if len(idx) == 0:
                continue
            rec = first[0] + idx[0]                                   # bước phục hồi (tính từ t0)
            offs.append(rec - L); durs.append(L); recs.append(rec)
        offs = np.asarray(offs)
        from scipy.stats import spearmanr
        res_k[c] = dict(n=int(len(g)), frac_deviated=dev / max(len(g), 1), n_recovered=int(len(offs)),
                        offset_median=float(np.median(offs)) if len(offs) else None,
                        offset_iqr=[float(np.percentile(offs, 25)), float(np.percentile(offs, 75))] if len(offs) else None,
                        frac_within_3=float(np.mean(np.abs(offs) <= 3)) if len(offs) else None,
                        spearman_rec_vs_label=float(spearmanr(recs, durs)[0]) if len(offs) > 2 else None)
        print('P3 k', k, c, res_k[c], flush=True)
    part3[f'k{int(k)}'] = res_k

json.dump(dict(part1_node_sets=part1, part2_children=part2, placebo=placebo, curves=curves_out,
               curve_lags=list(range(-PRE, POST)), outcomes=OUTCOMES, descriptive=DESCRIPTIVE, sd=SD,
               dist_quartiles_m=Q_EDGES.tolist(), part3_recovery=part3),
          open(HERE_OUT + 'a10_tn1_children.json', 'w'), indent=1)
print('xong')
