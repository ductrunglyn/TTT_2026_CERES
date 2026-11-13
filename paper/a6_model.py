import os
HERE_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis_out') + '/'
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts read cache/ relative to the repository root
import sys, json, numpy as np, torch
sys.path.insert(0, os.getcwd())
from configs import config as C
from data.dataset import WindowData, Normalizer
from predict import load_model
from evaluation.runner import CHUNK
from evaluation.metrics import survival
from models.losses import survival_curve
import report as R
SP = HERE_OUT + ''
dev = 'cuda'

def run_part(name, block, part, want_alpha=False):
    model, cfg = load_model(name, dev); model.eval()
    ns = cfg
    data = WindowData(block, context=model.receptive_field, out_steps=C.OUT_STEPS, device=dev,
                      norm_net=Normalizer(ns['norm_net']), norm_env=Normalizer(ns['norm_env']))
    ts, probs, hazs = [], [], []
    asum = np.zeros((C.N_CLASSES, 4)); acnt = np.zeros(C.N_CLASSES)
    with torch.no_grad():
        for s, e in data.runs(part):
            for a in range(s, e, CHUNK):
                b = data.batch([a], length=min(CHUNK, e - a))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model(b['x_net'], b['x_env'], b['parent'])
                ts.append(b['t_index'][0].cpu().numpy())
                probs.append(torch.softmax(out['state'].float(), -1)[0].cpu().numpy())
                hazs.append(out['hazard'][0].float().cpu().numpy().astype(np.float16))
                if want_alpha:
                    al = out['view_weights'][0].float()          # (L, N, V)
                    yy = b['y'][0]
                    for k in range(C.N_CLASSES):
                        m = yy == k
                        if m.any():
                            asum[k] += al[m].sum(0).cpu().numpy(); acnt[k] += int(m.sum())
    gate = model.env_gate() if hasattr(model, 'env_gate') else None
    return dict(t=np.concatenate(ts), prob=np.concatenate(probs), hazard=np.concatenate(hazs), gate=gate,
                alpha=(asum / np.maximum(acnt, 1)[:, None]), acnt=acnt, views=getattr(model, 'view_names', None))

def mixture_surv(prob, hazard, y):
    """prob (M,6), hazard (M,5,K) logits at anomalous steps -> S(h)=sum_c p(c|anom) S_c(h)."""
    pc = prob[:, 1:]; pc = pc / np.clip(pc.sum(1, keepdims=True), 1e-9, None)
    S = survival_curve(torch.as_tensor(hazard.astype(np.float32))).numpy()      # (M,5,K)
    return (pc[:, :, None] * S).sum(1)

trB = R.Truth('B'); te = R.part_steps(trB, 'test'); blocks = R.test_blocks(te)
out = {}
for name in ('reg_r1_wd', 'base_gwnet_r1'):
    p = run_part(name, 'B', 'test', want_alpha=(name == 'reg_r1_wd'))
    t = p['t']; y = trB.y[t]
    if name == 'reg_r1_wd':
        out['alpha_test'] = dict(views=p['views'], classes=list(C.CLASSES), alpha=p['alpha'].tolist(), n=p['acnt'].tolist(), gate=p['gate'])
        print('gate', p['gate']); print(np.round(p['alpha'], 3), p['acnt'])
    rows_mix, rows_or = [], []
    for blk in blocks:
        sel = np.isin(t, blk); tt = t[sel]; yy = y[sel]
        anom = yy > 0
        ti, ni = np.nonzero(anom)
        pr = p['prob'][sel][anom]; hz = p['hazard'][sel][anom].astype(np.float32)
        Sm = mixture_surv(pr, hz, yy[anom])
        So = survival_curve(torch.as_tensor(hz[np.arange(len(hz)), yy[anom] - 1])).numpy()
        tr_ = trB.t_rem[tt[ti], ni].astype(np.int64); ce = trB.cens[tt[ti], ni]
        rows_mix.append(survival(Sm, tr_, ce)); rows_or.append(survival(So, tr_, ce))
    out.setdefault(name, {})['blocks_mix'] = [[r['c_index'], r['ibs'], r['mae_median']] for r in rows_mix]
    out[name]['blocks_or'] = [[r['c_index'], r['ibs'], r['mae_median']] for r in rows_or]
    for tag, rows in (('mixture', rows_mix), ('oracle', rows_or)):
        for k in ('c_index', 'ibs', 'mae_median'):
            v = np.array([r[k] for r in rows]); out.setdefault(name, {}).setdefault(tag, {})[k] = (float(v.mean()), float(v.std(ddof=1)))
    print(name, json.dumps(out[name]))
    # diagnosis accuracy of cause among anomalous steps (cause posterior)
    pr_all = p['prob']; yy = y; an = yy > 0
    cause_pred = pr_all[an][:, 1:].argmax(1) + 1
    out[name]['cause_acc_given_anom'] = float((cause_pred == yy[an]).mean())
json.dump(out, open(SP + 'a6_model.json', 'w'), indent=1)
