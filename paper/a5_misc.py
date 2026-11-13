import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import numpy as np, pandas as pd, json, sys
from scipy.stats import spearmanr
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import split_codes, TRAIN, ADAPT
SP = HERE_OUT + ''
y = np.load('cache/A/y.npy').astype(np.int16); xA = np.load('cache/A/x_net.npy', mmap_mode='r'); eA = np.load('cache/A/x_env.npy', mmap_mode='r')
T, N = y.shape; code = split_codes('A', T); tr = np.flatnonzero(code == TRAIN)
cols = [c for v in C.VIEWS.values() for c in v]
# ---- env coupling: correlations of env vars with network columns (node-step level, train, normal only)
rng = np.random.default_rng(42)
tt = rng.choice(tr, 20000, replace=False)
Xn = np.asarray(xA[tt]).reshape(-1, len(cols)); En = np.asarray(eA[tt]).reshape(-1, len(C.ENV)); yy = y[tt].reshape(-1)
m = yy == 0
Xn, En = Xn[m], En[m]
env_names = [c for c in C.ENV if c not in ('missing_flag', 'hour_sin', 'hour_cos')]
net_sel = ['energy_harvested_j', 'soc', 'rssi_dbm', 'snr_db', 'pdr', 'etx', 'avg_queue_length', 'throughput_bps', 'energy_tx_j', 'radio_awake_s']
corr = {}
for e in env_names + ['hour_sin', 'hour_cos']:
    je = C.ENV.index(e); row = {}
    for nname in net_sel:
        jn = cols.index(nname); a, b = En[:, je], Xn[:, jn]; ok = np.isfinite(a) & np.isfinite(b)
        row[nname] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else float('nan')
    corr[e] = row
cdf = pd.DataFrame(corr).T.round(3); print(cdf)
cdf.to_csv(SP + 'a5_envcorr.csv')
# max abs corr of env with non-energy network features
nonE = [c for v in ('routing', 'link', 'traffic') for c in C.VIEWS[v]]
mx = {}
for e in env_names:
    je = C.ENV.index(e); best = (0, '')
    for c in nonE:
        jn = cols.index(c); a, b = En[:, je], Xn[:, jn]; ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 100 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            r = abs(np.corrcoef(a[ok], b[ok])[0, 1]); best = max(best, (r, c))
    mx[e] = best
print('max |r| with routing/link/traffic:', {k: (round(v[0], 3), v[1]) for k, v in mx.items()})
# ---- early severity vs duration (Spearman) on train episodes (uncensored)
ep = pd.read_parquet('cache/A/episodes.parquet')
ep = ep[(ep.t0 >= 0) & ~ep.censored].copy(); ep['dur'] = ep.t1 - ep.t0 + 1
ep = ep[np.isin(ep.t0, tr) & np.isin(ep.t1, tr)]
out = {}
for c in C.CAUSES:
    e = ep[ep.cause == c]
    if len(e) > 6000: e = e.sample(6000, random_state=42)
    first4 = np.stack([np.nanmean(np.asarray(xA[t0:t0 + 4, n - 1]), 0) for t0, n in zip(e.t0, e.node_id)])
    best = []
    for j, cn in enumerate(cols):
        a = first4[:, j]; ok = np.isfinite(a)
        if ok.sum() > 100 and np.std(a[ok]) > 0:
            r = spearmanr(a[ok], e.dur.to_numpy()[ok]).correlation; best.append((abs(r), r, cn))
    best.sort(reverse=True); out[c] = [(cn, round(float(r), 3)) for _, r, cn in best[:3]]
    print('early severity vs duration', c, len(e), out[c])
json.dump(out, open(SP + 'a5_early.json', 'w'), indent=1)
# ---- shift A-train(normal) vs B-adapt(normal)
yB = np.load('cache/B/y.npy').astype(np.int16); xB = np.load('cache/B/x_net.npy', mmap_mode='r')
cB = split_codes('B', yB.shape[0]); ad = np.flatnonzero(cB == ADAPT)
ta = rng.choice(tr, 12000, replace=False); tb = rng.choice(ad, 12000, replace=False)
XA = np.asarray(xA[ta]).reshape(-1, len(cols)); XB = np.asarray(xB[tb]).reshape(-1, len(cols))
mA = (y[ta].reshape(-1) == 0); mB = (yB[tb].reshape(-1) == 0)
XA, XB = XA[mA], XB[mB]
smd = (np.nanmean(XB, 0) - np.nanmean(XA, 0)) / np.sqrt((np.nanvar(XA, 0) + np.nanvar(XB, 0)) / 2 + 1e-12)
o = np.argsort(-np.abs(np.nan_to_num(smd)))
print('A-train vs B-adapt normal SMD top:', [(cols[i], round(float(smd[i]), 3)) for i in o[:10]])
print('median |SMD|', np.nanmedian(np.abs(smd)).round(3), 'share |SMD|>0.1', (np.abs(np.nan_to_num(smd)) > 0.1).mean().round(3))
pd.DataFrame({'feature': cols, 'smd': smd}).to_csv(SP + 'a5_shift.csv', index=False)
for nm in ('pdr', 'rssi_dbm', 'snr_db', 'etx', 'soc', 'hop_count_to_sink'):
    j = cols.index(nm); print(nm, 'A', np.nanmean(XA[:, j]).round(4), 'B', np.nanmean(XB[:, j]).round(4))
