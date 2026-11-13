"""Parse results/SUMMARY_CERES_r1.md into tables (list of dict(title, header, rows))."""
import re
import os
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'SUMMARY_CERES_r1.md')
def parse():
    lines = open(PATH, encoding='utf-8').read().split('\n')
    tabs, title, cur = [], '', None
    for ln in lines:
        if ln.startswith('#'): title = ln.strip('# ').strip()
        elif ln.startswith('**') and ln.strip().endswith(':**') or (ln.startswith('**') and ln.strip().endswith('**')): title = title.split(' / ')[0].split(' :: ')[0] + ' :: ' + ln.strip('* ').strip(':')
        if ln.startswith('|'):
            cells = [c.strip() for c in ln.strip().strip('|').split('|')]
            if cur is None: cur = dict(title=title, header=cells, rows=[])
            elif set(''.join(cells)) <= set('-: '): pass
            else: cur['rows'].append(cells)
        else:
            if cur is not None: tabs.append(cur); cur = None
    if cur: tabs.append(cur)
    return tabs
def ms(cell):
    """'0.7328 ± 0.0112' -> (0.7328, 0.0112); '—' -> None; '0.7440' -> (0.7440, None)"""
    c = cell.replace('**', '').strip()
    if c in ('—', '-', ''): return None
    m = re.match(r'^([+-]?\d+\.?\d*)\s*(?:±\s*(\d+\.?\d*))?(?:\s*\((\d+)/10\))?', c)
    if not m: return None
    return float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
if __name__ == '__main__':
    for i, t in enumerate(parse()): print(i, t['title'][:90], '|', t['header'][:3], len(t['rows']))
