"""Generate LaTeX result tables from results/SUMMARY_CERES_r1.md (no manual transcription of numbers)."""
import json, re, numpy as np
from summ import parse, ms
import os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'tabs') + '/'
os.makedirs(OUT, exist_ok=True)
ANA = os.path.join(HERE, 'analysis_out') + '/'
T = parse()
UP, DN = '$\\uparrow$', '$\\downarrow$'
def cell(c, dec, bold=False, sd=True, scale=1):
    v = ms(c)
    if v is None: return '--'
    m, s = v
    m = m * scale; s = s * scale if s is not None else s
    mean = f'{m:.{dec}f}'
    mean = f'\\textbf{{{mean}}}' if bold else mean
    return mean + (f'{{\\scriptsize$\\pm${s:.{dec}f}}}' if (sd and s is not None) else '')
def row_by(tab, prefix):
    for r in tab['rows']:
        if r[0].replace('**', '').startswith(prefix): return r
    raise KeyError(prefix)
def best_idx(tab_rows, col, hi=True):
    vals = [(ms(r[col])[0] if ms(r[col]) else None) for r in tab_rows]
    ok = [(v, i) for i, v in enumerate(vals) if v is not None]
    return (max(ok) if hi else min(ok))[1]
def write(name, s): open(OUT + name + '.tex', 'w').write(s)
DEC = [3, 3, 3, 3, 2, 2]
SCALE = [1, 1, 1, 1, 100, 1]
HDR = [f'T1 macro-F1 {UP}', f'T1 PR-AUC {UP}', f'T2 F1 {UP}', f'T3 C-index {UP}', f'T3 IBS $\\times10^{{2}}$ {DN}', f'T3 MAE {DN}']
HI = [True, True, True, True, False, False]
def table(rows_spec, tab, name, caption, label, first_col='Model', note=None, extra_rows_tab=None, size='\\footnotesize\\setlength{\\tabcolsep}{2pt}'):
    """rows_spec: list of (label, source prefix)."""
    rows = [row_by(tab, p) for _, p in rows_spec]
    bi = [best_idx(rows, 1 + j, HI[j]) for j in range(6)]
    s = f'\\begin{{table}}[!htbp]\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{0.17\\textwidth}}' + 'Z' * 6 + '@{}}\n\\toprule\n'
    s += first_col + ' & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
    for k, ((lab, _), r) in enumerate(zip(rows_spec, rows)):
        s += lab + ' & ' + ' & '.join(cell(r[1 + j], DEC[j], bold=(bi[j] == k), scale=SCALE[j]) for j in range(6)) + '\\\\\n'
    s += '\\botrule\n\\end{tabularx}\n'
    if note: s += f'\\begin{{tablenotes}}\\footnotesize\\item {note}\\end{{tablenotes}}\n'
    s += '\\end{table}\n'
    write(name, s)
# ---------------- main comparison
main_rows = [('\\textbf{CERES (ours)}', 'CERES'), ('Graph WaveNet', 'Graph WaveNet'), ('MTGNN', 'MTGNN'), ('STGCN', 'STGCN'),
             ('TimesNet', 'TimesNet'), ('iTransformer', 'iTransformer')]
table(main_rows, T[1], 'tab_main', 'Main comparison on the test set (ten consecutive segments, mean $\\pm$ SD). All models share the same input, heads, loss, decoder and training recipe, so differences come from the architecture. Best value per column in bold. T3 is evaluated on true anomalous node-steps with the head of the true cause (see Table~\\ref{tab:t3} for the cause-mixture variant).', 'tab:main')
# ---------------- single-task
sing = [('\\textbf{CERES (ours)}', 'CERES'), ('Histogram gradient boosting', 'HistGradientBoosting'), ('MS-TCN, causal', 'MS-TCN'),
        ('GDN, unsupervised', 'GDN'), ('ActionFormer, offline', 'ActionFormer'), ('Kaplan--Meier, true age', 'Kaplan'), ('DeepHit, true cause', 'DeepHit')]
rows = [row_by(T[2], p) for _, p in sing]
s = '\\begin{table}[!htbp]\n\\caption{Task-specific baselines on the test set (mean $\\pm$ SD over ten segments); a dash means that the method does not address the task. GDN is unsupervised and scores only the binary normal/anomalous decision; ActionFormer is an offline localiser that sees future steps; Kaplan--Meier and DeepHit receive the true age or the true cause of the episode.}\\label{tab:single}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nModel & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for k, ((lab, _), r) in enumerate(zip(sing, rows)):
    s += lab + ' & ' + ' & '.join(cell(r[1 + j], DEC[j], scale=SCALE[j]) for j in range(6)) + '\\\\\n'
    if k == 0: s += '\\midrule\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_single', s)
# ---------------- T3 oracle vs mixture
m = json.load(open(ANA + 'a6_model.json'))
def mm(name, tag, k, dec): v = m[name][tag][k]; return f'{v[0]:.{dec}f}\\,$\\pm$\\,{v[1]:.{dec}f}'
km = row_by(T[2], 'Kaplan'); dh = row_by(T[2], 'DeepHit')
s = '\\begin{table}[!htbp]\n\\caption{Remaining-time prognosis (T3) on true anomalous node-steps of the test set. ``True-cause head\'\' uses the survival head of the true cause; ``cause mixture\'\' weights the five cause-specific survival curves by the predicted cause posterior, as at deployment (mean $\\pm$ SD over ten segments).}\\label{tab:t3}\n\\small\n\\begin{tabularx}{\\textwidth}{@{}lZZZ@{}}\n\\toprule\nModel and survival input & C-index ' + UP + ' & IBS ' + DN + ' & MAE (steps) ' + DN + '\\\\\n\\midrule\n'
for lab, name in (('\\textbf{CERES}', 'reg_r1_wd'), ('Graph WaveNet', 'base_gwnet_r1')):
    s += f'{lab}, true-cause head & {mm(name, "oracle", "c_index", 3)} & {mm(name, "oracle", "ibs", 4)} & {mm(name, "oracle", "mae_median", 2)}\\\\\n'
    s += f'{lab}, cause mixture & {mm(name, "mixture", "c_index", 3)} & {mm(name, "mixture", "ibs", 4)} & {mm(name, "mixture", "mae_median", 2)}\\\\\n'
s += '\\midrule\nKaplan--Meier, true age and cause & ' + ' & '.join(cell(km[1 + j], [3, 4, 2][j - 3]) for j in (3, 4, 5)) + '\\\\\nDeepHit, true cause & ' + ' & '.join(cell(dh[1 + j], [3, 4, 2][j - 3]) for j in (3, 4, 5)) + '\\\\\n\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_t3', s)
# ---------------- ablation
abl = [('\\textbf{CERES (full)}', 'CERES đầy đủ'), ('without routing-tree supports', '− cây định tuyến'), ('without environment', '− môi trường'), ('early fusion instead of view attention', 'gộp sớm'),
       ('state head only (T1, T2)', 'chỉ head trạng thái'), ('hazard head only (T3)', 'chỉ head thời gian còn lại')]
table(abl, T[13], 'tab_ablation', 'Ablation of the components of CERES on the test set (mean $\\pm$ SD over ten segments). Each variant is retrained with the same recipe.', 'tab:ablation')
# paired
pr = [('without routing-tree supports', '− cây định tuyến'), ('without environment', '− môi trường'), ('early fusion', 'gộp sớm'), ('state head only', 'chỉ head trạng thái'), ('hazard head only', 'chỉ head thời gian còn lại')]
def pcell(c, dec, scale=1):
    mm_ = re.match(r'^([+-]?\d+\.?\d*)\s*±\s*(\d+\.?\d*)\s*\((\d+)/10\)', c.strip())
    if not mm_: return '--'
    return '\\begin{tabular}[t]{@{}c@{}}' + f'{float(mm_.group(1)) * scale:+.{dec}f}'.replace('-', '$-$') + f'\\\\[-1pt]{{\\scriptsize({mm_.group(3)}/10)}}\\end{{tabular}}'
s = '\\begin{table}[!htbp]\n\\caption{Segment-wise paired differences, CERES minus variant. Each entry is the mean difference over the ten test segments and, in brackets, the number of segments in which full CERES is better (for IBS and MAE, smaller is better).}\\label{tab:paired}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nCERES $-$ variant & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for lab, p in pr:
    r = [x for x in T[14]['rows'] if x[0].startswith(p)][0]
    s += lab + ' & ' + ' & '.join(pcell(r[1 + j], DEC[j], scale=SCALE[j]) for j in range(6)) + '\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_paired', s)
# ---------------- paired vs baselines
pb = [('Graph WaveNet', 'Graph WaveNet'), ('MTGNN', 'MTGNN'), ('STGCN', 'STGCN'), ('TimesNet', 'TimesNet'), ('iTransformer', 'iTransformer')]
s = '\\begin{table}[!htbp]\n\\caption{Segment-wise paired differences, CERES minus competing model, on the test set (same notation as Table~\\ref{tab:paired}).}\\label{tab:pairedbase}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nCERES $-$ model & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for lab, p in pb:
    r = [x for x in T[14]['rows'] if x[0].startswith(p)][0]
    s += lab + ' & ' + ' & '.join(pcell(r[1 + j], DEC[j], scale=SCALE[j]) for j in range(6)) + '\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_pairedbase', s)
# ---------------- continual learning: plasticity
cl = [('No adaptation (zero-shot)', 'Không thích nghi'), ('Fine-tuning', 'Fine-tune'), ('EWC, $\\lambda=10$', 'EWC λ = 10 '), ('EWC, $\\lambda=10^{4}$', 'EWC λ = 10000'), ('Replay', 'Replay')]
rows = []
for lab, p in cl:
    cand = [x for x in T[16]['rows'] if x[0].replace('**', '').startswith(p.strip())]
    rows.append((lab, [x for x in cand if (p != 'EWC λ = 10 ' or x[0].strip() == 'EWC λ = 10')][0]))
bi = [best_idx([r for _, r in rows], 1 + j, HI[j]) for j in range(6)]
s = '\\begin{table}[!htbp]\n\\caption{Adaptation to the new regime: test set B (mean $\\pm$ SD over ten segments). Adaptation uses the labelled first 20\\% of block B; the test segments follow it in time.}\\label{tab:cltest}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nMethod & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for k, (lab, r) in enumerate(rows):
    s += lab + ' & ' + ' & '.join(cell(r[1 + j], DEC[j], bold=(bi[j] == k), scale=SCALE[j]) for j in range(6)) + '\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_cltest', s)
# CL segment-wise improvement (adapted better than zero-shot)
imp = [('Fine-tuning', 'Fine-tune'), ('EWC, $\\lambda=100$', 'EWC λ = 100'), ('Replay', 'Replay')]
s = '\\begin{table}[!htbp]\n\\caption{Improvement obtained by adaptation, relative to the non-adapted model, on the test set. Each entry is the mean improvement over the ten segments (positive means better, for all metrics) and, in brackets, the number of segments in which the adapted model is better.}\\label{tab:clpaired}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nMethod & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for lab, p in imp:
    r = [x for x in T[14]['rows'] if x[0].startswith(p)][0]
    out = []
    for j in range(6):
        mm_ = re.match(r'^([+-]?\d+\.?\d*)\s*±\s*(\d+\.?\d*)\s*\((\d+)/10\)', r[1 + j].strip())
        d, w = float(mm_.group(1)), int(mm_.group(3))      # d = CERES - adapted ; w = segments where CERES (non-adapted) better
        gain = -d if HI[j] else d
        out.append('\\begin{tabular}[t]{@{}c@{}}' + f'{gain * SCALE[j]:+.{DEC[j]}f}'.replace('-', '$-$') + f'\\\\[-1pt]{{\\scriptsize({10 - w}/10)}}\\end{{tabular}}')
    s += lab + ' & ' + ' & '.join(out) + '\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_clpaired', s)
# CL stability: val block A
rows = []
for lab, p in cl:
    cand = [x for x in T[17]['rows'] if x[0].replace('**', '').startswith(p.strip())]
    rows.append((lab, [x for x in cand if (p != 'EWC λ = 10 ' or x[0].strip() == 'EWC λ = 10')][0]))
bi = [best_idx([r for _, r in rows], 1 + j, HI[j]) for j in range(6)]
s = '\\begin{table}[!htbp]\n\\caption{Stability: validation segments of the old regime (block A) after adaptation. Values are single numbers over the pooled validation segments; the first row is the model before adaptation.}\\label{tab:clval}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nMethod & ' + ' & '.join(HDR) + '\\\\\n\\midrule\n'
for k, (lab, r) in enumerate(rows):
    s += lab + ' & ' + ' & '.join(cell(r[1 + j], DEC[j], bold=(bi[j] == k), scale=SCALE[j]) for j in range(6)) + '\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_clval', s)
# ---------------- regularisation grid
cfgname = {'r0_base': 'default (no change)', 'r1_wd': 'weight decay $10^{-2}$', 'r2_drop': 'dropout 0.5', 'r3_noise': 'input noise, feature drop 0.1', 'r4_small': 'compact (0.30\\,M parameters)', 'r5_all': 'all regularisers combined'}
rows = [(r[0].split(':')[0].strip(), r) for r in T[19]['rows']]
par = {r[0]: r for r in T[21]['rows']}
cols = [0, 1, 2, 3, 5]
bi = {j: best_idx([r for _, r in rows], 1 + j, HI[j]) for j in cols}
hdr = [HDR[j] for j in cols] + ['val.\\ loss ' + DN]
s = '\\begin{table}[!htbp]\n\\caption{Sensitivity of CERES to the regularisation setting (test set, mean $\\pm$ SD over ten segments), with the validation loss of the selected epoch. The configuration reported as CERES in the other tables is the second row.}\\label{tab:reg}\n\\footnotesize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}' + 'Z' * 6 + '@{}}\n\\toprule\nSetting & ' + ' & '.join(hdr) + '\\\\\n\\midrule\n'
for k, (key, r) in enumerate(rows):
    s += cfgname[key] + ' & ' + ' & '.join(cell(r[1 + j], DEC[j], bold=(bi[j] == k), scale=SCALE[j]) for j in cols) + f' & {float(par[key][4]):.4f}\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
write('tab_reg', s)
# ---------------- efficiency
want = [('CERES', '\\textbf{CERES}'), ('CERES cấu hình r4_small', 'CERES, compact setting'), ('Graph WaveNet', 'Graph WaveNet'), ('MTGNN', 'MTGNN'), ('STGCN', 'STGCN'), ('TimesNet', 'TimesNet'), ('iTransformer', 'iTransformer'),
        ('HistGradientBoosting', 'Gradient boosting'), ('MS-TCN', 'MS-TCN'), ('GDN', 'GDN'), ('ActionFormer', 'ActionFormer'), ('DeepHit', 'DeepHit')]
s = '\\begin{table}[!htbp]\n\\caption{Cost of the models: parameters, training time until early stopping, inference time over the whole test set (79,436 steps $\\times$ 40 nodes) and latency for one new step of all 40 nodes (single RTX 5090, bf16 unless stated).}\\label{tab:eff}\n\\small\n\\begin{tabularx}{\\textwidth}{@{}lZZZZZ@{}}\n\\toprule\nModel & Parameters & Epochs & Training (min) & Test set (s) & One step (ms)\\\\\n\\midrule\n'
for p, lab in want:
    r = [x for x in T[22]['rows'] if x[0].replace('**', '').replace('(đề xuất)', '').strip().startswith(p)][0]
    s += f'{lab} & {r[2]} & {r[4]} & {r[5]} & {r[6]} & {r[7]}\\\\\n'
s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
s = s.replace('1.15 M', '1.15\\,M').replace('0.30 M', '0.30\\,M').replace('0.90 M', '0.90\\,M').replace('0.86 M', '0.86\\,M').replace('1.55 M', '1.55\\,M').replace('1.40 M', '1.40\\,M').replace('0.74 M', '0.74\\,M').replace('0.20 M', '0.20\\,M').replace('26.17 M', '26.17\\,M').replace('0.16 M', '0.16\\,M').replace('4.7 K', '4.7\\,K').replace('— (ngoại tuyến)', 'offline').replace('—', '--').replace('< 0,1', '$<$0.1').replace('— (phi tham số)', 'non-parametric').replace('180 cây', '180 trees')
write('tab_eff', s)
# ---------------- appendix: per-class and per-cause F1
cls = ['normal', 'congestion_burst', 'interference', 'link_degradation', 'node_failure', 'battery_drain']
labs = ['N', 'CB', 'INT', 'LD', 'NF', 'BD']
names = {'CERES': 'CERES', 'Graph WaveNet': 'Graph WaveNet', 'MTGNN': 'MTGNN', 'STGCN': 'STGCN', 'TimesNet': 'TimesNet', 'iTransformer': 'iTransformer', 'HistGradientBoosting': 'Gradient boosting', 'MS-TCN': 'MS-TCN', 'ActionFormer': 'ActionFormer'}
def class_table(tab, cols, collabs, name, caption, label, models):
    rows = [row_by(tab, p) for p in models]
    hdr = tab['header']
    idx = [hdr.index(c) for c in cols]
    bi = [best_idx(rows, i, True) for i in idx]
    s = f'\\begin{{table}}[!htbp]\n\\caption{{{caption}}}\\label{{{label}}}\n\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{0.17\\textwidth}}' + 'Z' * len(cols) + '@{}}\n\\toprule\nModel & ' + ' & '.join(collabs) + '\\\\\n\\midrule\n'
    for k, (p, r) in enumerate(zip(models, rows)):
        s += names[p] + ' & ' + ' & '.join(cell(r[i], 3, bold=(bi[j] == k)) for j, i in enumerate(idx)) + '\\\\\n'
    s += '\\botrule\n\\end{tabularx}\n\\end{table}\n'
    write(name, s)
class_table(T[4], cls, labs, 'tab_perclass', 'Node-state F1 per class on the test set (T1; mean $\\pm$ SD over ten segments). N: normal; CB: congestion burst; INT: interference; LD: link degradation; NF: node failure; BD: battery drain.', 'tab:perclass',
            ['CERES', 'Graph WaveNet', 'MTGNN', 'STGCN', 'TimesNet', 'iTransformer', 'HistGradientBoosting', 'MS-TCN'])
class_table(T[8], cls[1:], labs[1:], 'tab_percause', 'Episode-level F1 per cause on the test set (T2, IoU $\\geq 0.5$; mean $\\pm$ SD over ten segments).', 'tab:percause',
            ['CERES', 'Graph WaveNet', 'MTGNN', 'STGCN', 'TimesNet', 'iTransformer', 'HistGradientBoosting', 'MS-TCN', 'ActionFormer'])
print('tables written')
