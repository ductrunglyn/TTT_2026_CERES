import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import split_codes, TRAIN
y = np.load('cache/A/y.npy').astype(np.int16); par = np.load('cache/A/parent.npy').astype(np.int16)
T, N = y.shape
code = split_codes('A', T)
tr = np.flatnonzero(code == TRAIN)
meta = pd.read_csv(C.node_metadata_path('A')); meta = meta[meta.node_id.between(1, 40)].sort_values('node_id')
xy = meta[['x_m', 'y_m']].to_numpy(); D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
near = (D <= 25) & (D > 0)
print('physical degree: mean %.1f min %d max %d' % (near.sum(1).mean(), near.sum(1).min(), near.sum(1).max()))
print('sink dist range', )
# --- (A) lift of "same cause" co-occurrence by relation type
yt = y[tr]; pt = par[tr]
rng = np.random.default_rng(42)
res = {}
for ci, c in enumerate(C.CAUSES, start=1):
    base = ((yt == ci) & (yt >= 0)).sum() / (yt >= 0).sum()
    out = {'base': float(base)}
    # tree edge child->parent
    ti, ni = np.nonzero(pt >= 1)
    pn = pt[ti, ni] - 1
    yc, yp = yt[ti, ni], yt[ti, pn]
    ok = (yc >= 0) & (yp >= 0)
    a = ((yc == ci) & (yp == ci) & ok).sum() / max(((yp == ci) & ok).sum(), 1)
    out['tree_child_given_parent'] = float(a); out['tree_lift_cp'] = float(a / base)
    # parent given child
    b = ((yc == ci) & (yp == ci) & ok).sum() / max(((yc == ci) & ok).sum(), 1)
    out['tree_parent_given_child'] = float(b)
    # parent normal -> child c
    c0 = ((yc == ci) & (yp == 0) & ok).sum() / max(((yp == 0) & ok).sum(), 1)
    out['child_given_parent_normal'] = float(c0)
    # siblings
    # random pair at same time
    ni2 = rng.integers(0, N, size=len(ti)); same = ni2 == ni; ni2[same] = (ni2[same] + 1) % N
    yr = yt[ti, ni2]; ok2 = (yc >= 0) & (yr >= 0)
    r = ((yc == ci) & (yr == ci) & ok2).sum() / max(((yr == ci) & ok2).sum(), 1)
    out['random_pair_given'] = float(r); out['random_lift'] = float(r / base)
    # physical neighbours not tree-adjacent at t: sample random near neighbour
    nb_list = [np.flatnonzero(near[n]) for n in range(N)]
    nbr = np.array([rng.choice(nb_list[n]) for n in ni])
    # exclude tree adjacent (nbr == parent)
    keep = (nbr != pn) & (par[tr][ti, nbr] - 1 != ni)
    yq = yt[ti, nbr]; ok3 = (yc >= 0) & (yq >= 0) & keep
    s = ((yc == ci) & (yq == ci) & ok3).sum() / max(((yq == ci) & ok3).sum(), 1)
    out['phys_nontree_given'] = float(s); out['phys_lift'] = float(s / base)
    # far nodes (>25 m)
    far_list = [np.flatnonzero(D[n] > 25) for n in range(N)]
    fr = np.array([rng.choice(far_list[n]) if len(far_list[n]) else n for n in ni])
    yf = yt[ti, fr]; ok4 = (yc >= 0) & (yf >= 0)
    f = ((yc == ci) & (yf == ci) & ok4).sum() / max(((yf == ci) & ok4).sum(), 1)
    out['far_given'] = float(f); out['far_lift'] = float(f / base)
    res[c] = out
    print(c, {k: round(v, 4) for k, v in out.items()})
json.dump(res, open(HERE_OUT + 'a1_lift.json', 'w'), indent=1)
