import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import split_codes, TRAIN
SP = HERE_OUT + ''
y = np.load('cache/A/y.npy').astype(np.int16); par = np.load('cache/A/parent.npy').astype(np.int16)
x = np.load('cache/A/x_net.npy', mmap_mode='r'); T, N = y.shape
code = split_codes('A', T); trmask = code == TRAIN
cols = [c for v in C.VIEWS.values() for c in v]
feat = {'congestion_burst': 'rank', 'interference': 'rank', 'link_degradation': 'rssi_dbm', 'node_failure': 'parent_change_flag', 'battery_drain': 'energy_sleep_j'}
X = {f: np.asarray(x[:, :, cols.index(f)]).astype(np.float32) for f in set(feat.values())}
# baseline stats: node-steps that are normal child of a normal parent, in train
ti, ni = np.nonzero((par >= 1) & trmask[:, None])
pn = par[ti, ni] - 1
ok = (y[ti, ni] == 0) & (y[ti, pn] == 0)
base = {f: (np.nanmean(X[f][ti[ok], ni[ok]]), np.nanstd(X[f][ti[ok], ni[ok]])) for f in X}
ep = pd.read_parquet('cache/A/episodes.parquet')
lags = np.arange(-12, 37)
res = {}
rng = np.random.default_rng(42)
for c in C.CAUSES:
    e = ep[(ep.cause == c)]
    e = e[(e.t0 >= 12) & (e.t0 + 36 < T)]
    e = e[[bool(trmask[a - 12:a + 37].all()) and y[a - 1, n - 1] == 0 for a, n in zip(e.t0, e.node_id)]]
    if len(e) > 1500: e = e.sample(1500, random_state=42)
    f = feat[c]; mu, sd = base[f]
    sums = np.zeros(len(lags)); cnts = np.zeros(len(lags)); sq = np.zeros(len(lags))
    for t0, n in zip(e.t0.to_numpy(), e.node_id.to_numpy() - 1):
        for j, k in enumerate(lags):
            t = t0 + k
            ch = np.flatnonzero((par[t] == n + 1) & (y[t] == 0))
            if len(ch):
                v = (X[f][t, ch] - mu) / sd; v = v[np.isfinite(v)]
                sums[j] += v.sum(); sq[j] += (v ** 2).sum(); cnts[j] += len(v)
    m = sums / np.maximum(cnts, 1); s = np.sqrt(np.maximum(sq / np.maximum(cnts, 1) - m ** 2, 0)) / np.sqrt(np.maximum(cnts, 1))
    res[c] = dict(feature=f, n_ep=int(len(e)), mean=m.tolist(), se=s.tolist(), n=cnts.tolist())
    print(c, f, len(e), 'pre', np.round(m[:12].mean(), 3), 'post(0..11)', np.round(m[12:24].mean(), 3))
res['lags'] = lags.tolist()
# lag curve for parent difference
lagc = {}
for k in (1, 2, 3, 6, 12, 24, 48, 96, 144, 288, 576):
    d = ((par[k:] != par[:-k]) & (par[k:] >= 0) & (par[:-k] >= 0)).mean(); lagc[k] = float(d)
res['parent_diff_lag'] = lagc; print(lagc)
json.dump(res, open(SP + 'a7_triggered.json', 'w'))
