import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import numpy as np, pandas as pd, json, sys
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import split_codes, TRAIN
y = np.load('cache/A/y.npy').astype(np.int16)
x = np.load('cache/A/x_net.npy', mmap_mode='r'); xe = np.load('cache/A/x_env.npy', mmap_mode='r')
T, N = y.shape
code = split_codes('A', T); tr = np.flatnonzero(code == TRAIN)
rng = np.random.default_rng(42)
cols = [(v, c) for v, cs in C.VIEWS.items() for c in cs] + [('environment', c) for c in C.ENV]
# sample node-steps
tt = rng.choice(tr, size=60000, replace=False); nn = rng.integers(0, N, size=60000)
# build samples per class
ys = y[tt, nn]; ok = ys >= 0
tt, nn, ys = tt[ok], nn[ok], ys[ok]
def feats(t, n):
    return np.concatenate([np.asarray(x[t, n]), np.asarray(xe[t, n])], axis=1) if False else None
# fancy-index memmap rows: load train subset into RAM per needed rows
rows = np.stack([tt, nn], 1)
F = np.concatenate([np.stack([np.asarray(x[t, n]) for t, n in rows]), np.stack([np.asarray(xe[t, n]) for t, n in rows])], axis=1)
print(F.shape, np.bincount(ys))
# oversample cause rows: draw extra specifically for rare classes
extra = []
for ci in range(1, 6):
    idx = np.argwhere(y[tr] == ci)
    pick = idx[rng.choice(len(idx), size=min(15000, len(idx)), replace=False)]
    t_, n_ = tr[pick[:, 0]], pick[:, 1]
    fx = np.concatenate([np.stack([np.asarray(x[t, n]) for t, n in zip(t_, n_)]), np.stack([np.asarray(xe[t, n]) for t, n in zip(t_, n_)])], axis=1)
    extra.append((ci, fx))
norm = F[ys == 0]
res = {}
for ci, fx in extra:
    row = {}
    for j, (v, c) in enumerate(cols):
        a, b = fx[:, j], norm[:, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 50 or len(b) < 50 or np.nanstd(np.r_[a, b]) < 1e-9:
            row[(v, c)] = 0.5; continue
        s = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
        row[(v, c)] = max(s, 1 - s)
    res[C.CAUSES[ci - 1]] = row
tab = pd.DataFrame({k: pd.Series(v) for k, v in res.items()})
tab.index = pd.MultiIndex.from_tuples(tab.index, names=['view', 'feature'])
tab.to_csv(HERE_OUT + 'a4_auc.csv')
pd.set_option('display.width', 200)
print(tab.groupby('view').max().round(3))
for c in C.CAUSES:
    s = tab[c].sort_values(ascending=False).head(4)
    print(c, [(i[1], round(v, 3)) for i, v in s.items()])
