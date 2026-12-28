"""Usage: python tools/children_false_alarms.py results/CHILDREN_FA.json [hậu tố seed, vd. _s43]
False alarms on label-normal children of exposed parents (test set, block B).
Child relation: (a) current parent at step t; (b) parent held just before the parent's episode onset
(captures children that re-route away from a failed relay). Per test segment (10 contiguous), mean ± SD."""
import json, sys
import numpy as np
sys.path.insert(0, '.')
from configs import config as C

y = np.load('cache/B/y.npy').astype(np.int16)          # (T, N), -1 masked
par = np.load('cache/B/parent.npy').astype(np.int32)   # -1 no route, 0 sink, 1..N
T, N = y.shape
SUF = sys.argv[2] if len(sys.argv) > 2 else ''
runs = {k: v + SUF for k, v in {'CERES': 'reg_r1_wd', 'no routing': 'abl_no_routing_r1', 'GWNet': 'base_gwnet_r1',
        'static tree': 'tn2_static', 'undirected': 'tn2_undirected'}.items()}
t_test = np.load(f'results/reg_r1_wd{SUF}/pred_test.npz')['t']
segs = np.array_split(np.arange(len(t_test)), C.N_TEST_BLOCKS)

# parent label at current parent
def parent_label(pmat):
    pl = np.full((T, N), -2, np.int16)
    ok = pmat >= 1
    rows = np.nonzero(ok)
    pl[rows] = y[rows[0], pmat[rows] - 1]
    return pl
pl_cur = parent_label(par)
# onset-based: for each node k and each of its episodes (runs of cause c), children = nodes whose parent was k at onset-1;
# mark those children over the episode span with parent cause c
pl_onset = np.full((T, N), -2, np.int16)
for k in range(N):
    lab = y[:, k]
    anom = lab >= 1
    d = np.diff(np.concatenate([[0], anom.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if a == 0: continue
        kids = np.flatnonzero(par[a - 1] == k + 1)
        for j in kids:
            seg = slice(a, b)
            sel = pl_onset[seg, j]
            pl_onset[seg, j] = np.where(sel == -2, lab[a], sel)
ref_rel = {'current parent': pl_cur, 'parent before onset': pl_onset}

out = {}
for name, run in runs.items():
    z = np.load(f'results/{run}/pred_test.npz')
    assert (z['t'] == t_test).all()
    pred = z['prob'].astype(np.float32).argmax(-1)       # (Tt, N)
    yt = y[t_test]
    res = {}
    for rel, PL in ref_rel.items():
        plt = PL[t_test]
        for c in range(0, 6):
            grp = (yt == 0) & (plt == c)
            fa, mis, cnt = [], [], []
            for s in segs:
                g = grp[s]; p = pred[s]
                n = g.sum()
                cnt.append(int(n))
                fa.append(float((p[g] != 0).mean()) if n else np.nan)
                mis.append(float((p[g] == c).mean()) if (n and c > 0) else np.nan)
            res[f'{rel}|{C.CLASSES[c]}'] = dict(n=int(np.sum(cnt)), fa=fa, mis=mis)
    out[name] = res
json.dump(out, open(sys.argv[1], 'w'))
# print summary
for rel in ref_rel:
    print('==', rel)
    for c in range(6):
        key = f'{rel}|{C.CLASSES[c]}'
        line = f'{C.CLASSES[c]:18s} n={out["CERES"][key]["n"]:7d} '
        for name in runs:
            fa = np.array(out[name][key]['fa'])
            line += f'| {name[:10]:10s} FA {np.nanmean(fa)*100:5.2f}% '
        print(line)
    for c in range(1, 6):
        key = f'{rel}|{C.CLASSES[c]}'
        base = np.array(out['CERES'][key]['fa'])
        for other in ['no routing', 'GWNet', 'static tree', 'undirected']:
            o = np.array(out[other][key]['fa'])
            d = o - base
            print(f'   {C.CLASSES[c]:18s} {other:15s} - CERES: FA {np.nanmean(d)*100:+.2f} pp (CERES lower in {int(np.sum(d>0))}/10)'
                  f'  misattr CERES {np.nanmean(out["CERES"][key]["mis"])*100:.2f}% vs {np.nanmean(out[other][key]["mis"])*100:.2f}%')
