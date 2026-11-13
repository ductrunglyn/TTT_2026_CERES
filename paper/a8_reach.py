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
code = split_codes('A', T); tr = np.flatnonzero(code == TRAIN)
cols = [c for v in C.VIEWS.values() for c in v]
feat = {'congestion_burst': 'rank', 'interference': 'rank', 'link_degradation': 'rssi_dbm', 'node_failure': 'parent_change_flag', 'battery_drain': 'energy_sleep_j'}
X = np.asarray(x[tr]); yt = y[tr]; pt = par[tr]
res = {}
# 1-hop: child normal, parent cause c ; 2-hop: node normal, parent normal, grandparent cause c ; 3-hop: + great-grandparent
def chain(k):
    ti, ni = np.nonzero(pt >= 1); anc = [ni]
    cur = ni; valid = np.ones(len(ti), bool)
    for _ in range(k):
        pp = pt[ti, cur]; valid &= pp >= 1; cur = np.where(pp >= 1, pp - 1, 0); anc.append(cur)
    return ti[valid], [a[valid] for a in anc]
ref = {}
for k in (1, 2, 3):
    ti, anc = chain(k)
    labs = [yt[ti, a] for a in anc]
    xs = {f: X[ti, anc[0], cols.index(f)] for f in set(feat.values())}
    base = np.ones(len(ti), bool)
    for l in labs: base &= (l == 0)
    for ci, c in enumerate(C.CAUSES, start=1):
        m = np.ones(len(ti), bool)
        for l in labs[:-1]: m &= (l == 0)
        m &= labs[-1] == ci
        f = feat[c]; mu, sd = np.nanmean(xs[f][base]), np.nanstd(xs[f][base])
        smd = (np.nanmean(xs[f][m]) - mu) / sd
        res.setdefault(c, {})[k] = (float(smd), int(m.sum()))
        print(k, c, f, round(float(smd), 3), int(m.sum()))
json.dump(res, open(SP + 'a8_reach.json', 'w'))
