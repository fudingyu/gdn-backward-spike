# Parse OPT_GRAD probe lines from run_probe_attn.log.
# Format: OPT_GRAD iter=<n> name=<param>|acc type=f32 ne=<ne> keep=0 min=.. max=.. absmax=.. mean=.. nan=<n> sampled=<n> op=<op> ptr=<p>
# Output: per-iter tables of absmax per param class, plus flagging of anomalies
# (absmax jumps, sign asymmetry, nan counts).
import re, sys
from collections import defaultdict

LOG = sys.argv[1] if len(sys.argv) > 1 else 'run_probe_attn.log'
pat = re.compile(
    r'OPT_GRAD iter=(\d+) name=([^\s]+)\|acc .*?min=(\S+) max=(\S+) absmax=(\S+) mean=(\S+) nan=(\d+)')

series = defaultdict(dict)   # name -> {iter: (min,max,absmax,mean,nan)}
for line in open(LOG, errors='replace'):
    m = pat.search(line)
    if m:
        it = int(m.group(1))
        name, mn, mx, am, mean, nan = m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6)), int(m.group(7))
        series[name][it] = (mn, mx, am, mean, nan)

names = sorted(series)
iters = sorted(set().union(*[set(s) for s in series.values()]))
print(f'params: {len(names)}  iters: {len(iters)} ({iters[0] if iters else "-"}..{iters[-1] if iters else "-"})')

# classify
def cls(n):
    if 'qkv' in n: return 'qkv'
    if 'attn_gate' in n: return 'gate'
    if 'attn_output' in n: return 'output'
    if '.attn_q.' in n: return 'q'
    if '.attn_k.' in n: return 'k'
    if '.attn_v.' in n: return 'v'
    return 'other'

# 1. per-iter max absmax across params of each class (grouped by block range)
blocks = defaultdict(dict)  # (cls, blk) -> {iter: absmax}
for n, s in series.items():
    m = re.match(r'blk\.(\d+)\.', n)
    blk = int(m.group(1)) if m else -1
    blocks[(cls(n), blk)] = {it: v[2] for it, v in s.items()}

allits = sorted(set().union(*[set(v) for v in blocks.values()]))
hdr = 'iter  ' + ' '.join(f'{c}b{b:>2d}' for (c, b) in sorted(blocks, key=lambda x: (x[1], x[0])))
print(hdr)
for it in allits:
    if it % 40 and it != allits[-1]:
        continue
    row = f'{it:5d} '
    for key in sorted(blocks, key=lambda x: (x[1], x[0])):
        row += f'{blocks[key].get(it, float("nan")):8.3g}'
    print(row)

# 2. anomaly scan: largest single-step absmax jumps
print('\n== largest absmax jumps (ratio vs previous probe) ==')
events = []
for n, s in series.items():
    its = sorted(s)
    for a, b in zip(its, its[1:]):
        am0, am1 = s[a][2], s[b][2]
        if am0 > 1e-12 and am1 / am0 > 3.0 and am1 > 1e-6:
            events.append((am1 / am0, b, n, am0, am1, s[b][4]))
events.sort(reverse=True)
for r, it, n, a0, a1, nan in events[:25]:
    print(f'  iter {it:5d} {n:42s} {a0:.4g} -> {a1:.4g}  x{r:.1f}  nan={nan}')

# 3. per-param: first iter where absmax > 1, > 100
print('\n== first absmax crossing ==')
for n in names:
    s = series[n]
    f1 = next((it for it in sorted(s) if s[it][2] > 1.0), None)
    f2 = next((it for it in sorted(s) if s[it][2] > 100.0), None)
    f3 = next((it for it in sorted(s) if s[it][4] > 0), None)
    if f1 is not None or f3 is not None:
        print(f'  {n:42s} >1@{f1}  >100@{f2}  nan@{f3}')
