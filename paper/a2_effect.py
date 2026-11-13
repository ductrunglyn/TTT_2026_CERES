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
ti, ni = np.nonzero(pt >= 1)
pn = pt[ti, ni] - 1
yc, yp = yt[ti, ni], yt[ti, pn]
Xc = X[ti, ni]                       # child features
base_mask = (yc == 0) & (yp == 0)
mu = np.nanmean(Xc[base_mask], 0); sd = np.nanstd(Xc[base_mask], 0); sd[sd < 1e-9] = 1
out = {}
for ci, c in enumerate(C.CAUSES, start=1):
    m = (yc == 0) & (yp == ci)
    smd = (np.nanmean(Xc[m], 0) - mu) / sd
    order = np.argsort(-np.abs(np.nan_to_num(smd)))[:6]
    out[c] = dict(n=int(m.sum()), top=[(cols[i], round(float(smd[i]), 3)) for i in order])
    print(c, int(m.sum()), out[c]['top'])
# NF parent: also rate of child route loss / parent change
ri = cols.index('route_valid'); pi = cols.index('parent_change_flag')
for ci, c in enumerate(C.CAUSES, start=1):
    m = (yc == 0) & (yp == ci)
    print(c, 'child route_valid', np.nanmean(Xc[m, ri]).round(4), 'vs', np.nanmean(Xc[base_mask, ri]).round(4),
          '| child parent_change', np.nanmean(Xc[m, pi]).round(4), 'vs', np.nanmean(Xc[base_mask, pi]).round(4))
json.dump(out, open(HERE_OUT + 'a2_effect.json', 'w'), indent=1)
