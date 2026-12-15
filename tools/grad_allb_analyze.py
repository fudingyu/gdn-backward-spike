import re, sys, math
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else 'run_probe_allb.log'
max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9

pat = re.compile(r'OPT_GRAD iter=(\d+) name=(.*?)\|(acc|m|v) .*?absmax=(\S+) mean=(\S+) nan=(\d+)')
series = defaultdict(dict)   # name|stream -> iter -> (absmax, nan)
for line in open(path, encoding='utf-8', errors='replace'):
    m = pat.search(line)
    if not m: continue
    it = int(m.group(1))
    if it > max_iter: continue
    series[m.group(2) + '|' + m.group(3)][it] = (float(m.group(4)), float(m.group(6)), m.group(5) == 'nan')

def cls(name):
    t = name.split('.', 2)[2] if name.count('.') >= 2 else name
    layer = int(name.split('.')[1])
    return layer, t.replace('.weight.lora_b', '')

# 1) per-class baseline: median acc absmax over iters, per layer
print('=== acc absmax by (layer, class): median / max over available iters ===')
agg = defaultdict(list)
firstnan = {}
for key, ts in series.items():
    if not key.endswith('|acc'): continue
    name = key[:-4]
    layer, t = cls(name)
    vals = [v[0] for v in ts.values()]
    nans = sorted(i for i, v in ts.items() if v[1] > 0)
    if nans and name not in firstnan: firstnan[name] = nans[0]
    agg[(layer, t)].append((sum(vals)/len(vals), max(vals)))
rows = sorted(agg.items())
print(f"{'layer':>5s} {'class':>14s} {'mean_absmax':>12s} {'max_absmax':>12s}  n_tensors")
for (layer, t), lst in rows:
    mm = sum(x[0] for x in lst)/len(lst)
    mx = max(x[1] for x in lst)
    print(f'{layer:5d} {t:>14s} {mm:12.3g} {mx:12.3g}  {len(lst)}')

print()
print('=== first all/any-NaN acc per tensor (explosion order) ===')
for name, it in sorted(firstnan.items(), key=lambda kv: kv[1]):
    print(f'iter {it:6d}  {name}')

print()
print('=== top-15 largest acc absmax growth (last vs first quarter) ===')
grow = []
for key, ts in series.items():
    if not key.endswith('|acc'): continue
    its = sorted(ts)
    if len(its) < 8: continue
    q = max(2, len(its)//4)
    a = sum(ts[i][0] for i in its[:q])/q
    b = sum(ts[i][0] for i in its[-q:])/q
    grow.append((b/max(a, 1e-30), b/a if a > 0 else float('inf'), its[-1], key[:-4], a, b))
for ratio, _, last_it, name, a, b in sorted(grow, reverse=True)[:15]:
    print(f'iter{last_it:6d} {name:44s} {a:10.3g} -> {b:10.3g}  x{ratio:8.3g}')
