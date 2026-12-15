#!/usr/bin/env python
# Extract per-iteration training loss from finetune logs (progress-bar lines, \r-separated)
# and print 100-iteration window means/mins. Optional baseline diff:
#   python traj_cmp.py --cmp run_real_full_v2.log run_reset_a1.log
# Pairs per-iteration losses where both runs have data and prints window-level differences.
import re, sys

def traj(path):
    pts = []
    with open(path, 'rb') as f:
        data = f.read().replace(b'\r', b'\n').decode('utf-8', 'replace')
    for m in re.finditer(r'data=(\d+)/(\d+) loss=([\d.]+)', data):
        pts.append((int(m.group(1)), float(m.group(3))))
    # dedupe (log may contain the line twice from flush), keep last
    d = {}
    for i, l in pts:
        d[i] = l
    return sorted(d.items())

def summarize(name, pts, step=100, lo=0, hi=None):
    if not pts:
        print(f'{name}: NO DATA')
        return
    hi = hi if hi is not None else pts[-1][0]
    best = min(pts, key=lambda p: p[1])
    print(f'{name}: n={len(pts)} range={pts[0][0]}..{pts[-1][0]} min=iter {best[0]} loss {best[1]:.4f}')
    a = lo
    while a < hi:
        b = min(a + step, hi)
        w = [l for i, l in pts if a < i <= b]
        if w:
            print(f'  {a:5d}-{b:5d}: mean {sum(w)/len(w):.4f} min {min(w):.4f}')
        a = b

def diff(name, pts, base, step=100):
    bd = dict(base)
    hi = min(pts[-1][0], base[-1][0] if base else 0)
    print(f'--- {name} vs baseline, window means (paired iters) ---')
    a = 0
    while a < hi:
        b = min(a + step, hi)
        pair = [(l, bd[i]) for i, l in pts if a < i <= b and i in bd]
        if pair:
            ma = sum(x for x, _ in pair) / len(pair)
            mb = sum(y for _, y in pair) / len(pair)
            print(f'  {a:5d}-{b:5d}: {ma:.4f} vs {mb:.4f}  diff {ma-mb:+.4f}')
        a = b

if __name__ == '__main__':
    args = sys.argv[1:]
    cmp_base = None
    if args and args[0] == '--cmp':
        cmp_base = args[1]
        args = args[2:]
    trajs = {p: traj(p) for p in args}
    for p, t in trajs.items():
        summarize(p, t)
    if cmp_base:
        base = trajs.get(cmp_base)
        for p, t in trajs.items():
            if p != cmp_base:
                diff(p, t, base)
