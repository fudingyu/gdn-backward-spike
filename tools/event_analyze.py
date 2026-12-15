# Analyze run_event_probe2.log (exact keep-alive grad dumps).
# For each iter: kept tensors with nan/inf, ordered by node index -> the first one is where the
# non-finite value is BORN (its dump-time content is exact because kept alive).
import re, sys
from collections import defaultdict

LOG = sys.argv[1] if len(sys.argv) > 1 else 'run_event_probe2.log'
pat = re.compile(
    r'GRAD_DUMP iter=(\d+) node=(\d+) name=grad for (.+?) op=(\S+) type=(\S+) ne=\[([0-9,]+)\] '
    r'min=(\S+) max=(\S+) absmax=(\S+) mean=(\S+) nan=(\d+) inf=(\d+) first_bad=(-?\d+) (.*)')
bad = defaultdict(list)
allrows = defaultdict(int)
for line in open(LOG, errors='replace'):
    m = pat.match(line)
    if m:
        it = int(m.group(1))
        allrows[it] += 1
        nan, inf, fb = int(m.group(11)), int(m.group(12)), int(m.group(13))
        if nan + inf > 0:
            bad[it].append((int(m.group(2)), m.group(3), m.group(4), nan, inf, fb, m.group(6), m.group(14)))

its = sorted(allrows)
print('dumped tensors per iter:', {it: allrows[it] for it in its[:24]})
for it in its:
    if not bad[it]:
        continue
    lst = sorted(bad[it])
    print('iter %d: %d bad kept tensors; first 6 by node:' % (it, len(lst)))
    for node, name, op, nan, inf, fb, ne, src in lst[:6]:
        print('   node=%-6d %-30s op=%-12s nan=%-8d inf=%d fb=%-8d ne=[%s]' % (node, name[:30], op, nan, inf, fb, ne))
        if src:
            print('        %s' % src[:200])
