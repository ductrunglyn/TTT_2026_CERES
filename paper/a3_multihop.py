import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import split_codes, TRAIN
y = np.load('cache/A/y.npy').astype(np.int16); par = np.load('cache/A/parent.npy').astype(np.int16)
x = np.load('cache/A/x_net.npy', mmap_mode='r')
T, N = y.shape
code = split_codes('A', T); tr = np.flatnonzero(code == TRAIN)
cols = [c for v in C.VIEWS.values() for c in v]
X = np.asarray(x[tr]); yt = y[tr]; pt = par[tr]
# 2-hop: node n, parent p=pt[n], grandparent g=pt[p]
ti, ni = np.nonzero(pt >= 1)
pn = pt[ti, ni] - 1
gpar = pt[ti, pn]
m2 = gpar >= 1
ti, ni, pn, gn = ti[m2], ni[m2], pn[m2], gpar[m2] - 1
yc, yp, yg = yt[ti, ni], yt[ti, pn], yt[ti, gn]
Xc = X[ti, ni]
base = (yc == 0) & (yp == 0) & (yg == 0)
mu = np.nanmean(Xc[base], 0); sd = np.nanstd(Xc[base], 0); sd[sd < 1e-9] = 1
out = {}
for ci, c in enumerate(C.CAUSES, start=1):
    m = (yc == 0) & (yp == 0) & (yg == ci)
    smd = (np.nanmean(Xc[m], 0) - mu) / sd
    order = np.argsort(-np.abs(np.nan_to_num(smd)))[:4]
    out[c] = dict(n=int(m.sum()), top=[(cols[i], round(float(smd[i]), 3)) for i in order])
    print('grandchild', c, int(m.sum()), out[c]['top'])
# share of node-steps by depth hop (raw) and anomaly rate by depth
hi = cols.index('hop_count_to_sink')
hop = X[:, :, hi]
for h in (1, 2, 3):
    mk = (hop == h) & (yt >= 0)
    r = {c: round(float((yt[mk] == ci).mean()), 4) for ci, c in enumerate(C.CAUSES, start=1)}
    print('hop', h, int(mk.sum()), r)
# onset ordering within events
ep = pd.read_parquet('cache/A/episodes.parquet')
meta = pd.read_csv(C.node_metadata_path('A')); meta = meta[meta.node_id.between(1, 40)].sort_values('node_id')
xy = meta[['x_m', 'y_m']].to_numpy(); sink = np.array([0.0, 0.0])
print(meta.columns.tolist()); print(meta.head(3))
g = ep.groupby('event_id')
sz = g.size(); print('nodes per event by cause:'); 
ev = g.agg(cause=('cause', 'first'), n=('node_id', 'size'), t0min=('t0', 'min'), t0max=('t0', 'max'), t1min=('t1', 'min'), t1max=('t1', 'max'))
ev['spread0'] = ev.t0max - ev.t0min; ev['same'] = (ev.t0max == ev.t0min) & (ev.t1max == ev.t1min)
print(ev.groupby('cause').agg(events=('n', 'size'), nodes_med=('n', 'median'), nodes_mean=('n', 'mean'), same=('same', 'mean'), spread_med=('spread0', 'median'), spread_p90=('spread0', lambda s: s.quantile(.9))))
print('overall events', len(ev), 'single-node', (ev.n == 1).mean(), 'multi with all same start/end', ev[ev.n > 1].same.mean())
json.dump(out, open(HERE_OUT + 'a3_grand.json', 'w'), indent=1)
