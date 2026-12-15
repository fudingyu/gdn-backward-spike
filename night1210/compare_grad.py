# -*- coding: utf-8 -*-
"""Compare two GRAD_DUMP logs layer by layer (CPU vs Vulkan).

Parses the `GRAD_DUMP iter=... node=... name=... op=... type=... ne=[...] min= max= absmax=
mean= nan= inf= ...` lines emitted by ggml-opt.cpp under GGML_DUMP_GRAD_PATTERNS, then
reports, per tensor, the relative difference of absmax and mean.

Why absmax/mean: the dump exposes statistics, not raw elements, so the comparison is
statistical. absmax is the most sensitive summary (a single bad element shows up), mean is
robust to reordering. A layer that is systematically wrong shows up in both.

Usage:
  python -I compare_grad.py night1210/gradcmp/cpu.log night1210/gradcmp/vk.log
"""
import math
import re
import sys

PAT = re.compile(
    r'GRAD_DUMP iter=(\d+) node=(\d+) name=(.+?) op=(\S+) type=(\S+) '
    r'ne=\[(\d+),(\d+),(\d+),(\d+)\] min=(\S+) max=(\S+) absmax=(\S+) mean=(\S+) '
    r'nan=(\d+) inf=(\d+)')


def parse(path):
    out = {}
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f.read().replace(chr(13), chr(10)).split(chr(10)):
            if 'GRAD_DUMP' not in line:
                continue
            m = PAT.search(line)
            if not m:
                continue
            name = m.group(3)
            ne = tuple(int(m.group(i)) for i in range(6, 10))
            rec = dict(
                name=name, op=m.group(4), type=m.group(5), ne=ne,
                min=float(m.group(10)), max=float(m.group(11)),
                absmax=float(m.group(12)), mean=float(m.group(13)),
                nan=int(m.group(14)), inf=int(m.group(15)),
            )
            # the same tensor can appear in both the grad graph and the opt graph; keep the
            # entry with the larger absmax so a real tensor is never shadowed by a stale copy
            prev = out.get(name)
            if prev is None or abs(rec['absmax']) > abs(prev['absmax']):
                out[name] = rec
    return out


def rel(a, b):
    d = max(abs(a), abs(b))
    return 0.0 if d == 0 else abs(a - b) / d


def main():
    cpu = parse(sys.argv[1])
    vk = parse(sys.argv[2])
    only_cpu = sorted(set(cpu) - set(vk))
    only_vk = sorted(set(vk) - set(cpu))
    both = sorted(set(cpu) & set(vk))

    print('tensors: cpu=%d vk=%d  common=%d  only_cpu=%d  only_vk=%d'
          % (len(cpu), len(vk), len(both), len(only_cpu), len(only_vk)))

    rows = []
    for n in both:
        a, b = cpu[n], vk[n]
        if a['ne'] != b['ne']:
            rows.append((999.0, 999.0, n, a, b, 'SHAPE_MISMATCH'))
            continue
        rows.append((rel(a['absmax'], b['absmax']), rel(a['mean'], b['mean']), n, a, b, ''))

    bad_nan = [r for r in rows if r[3]['nan'] or r[3]['inf'] or r[4]['nan'] or r[4]['inf']]
    rows.sort(key=lambda r: -max(r[0], r[1]))

    print()
    print('%-46s %12s %12s %8s %12s %12s %8s' % (
        'tensor', 'cpu_absmax', 'vk_absmax', 'd%', 'cpu_mean', 'vk_mean', 'd%'))
    for ra, rm, n, a, b, note in rows[:25]:
        print('%-46s %12.5g %12.5g %7.2f%% %12.5g %12.5g %7.2f%% %s' % (
            n[:46], a['absmax'], b['absmax'], 100 * ra, a['mean'], b['mean'], 100 * rm, note))

    worst_a = max(r[0] for r in rows) if rows else 0
    worst_m = max(r[1] for r in rows) if rows else 0
    n_over = lambda t: sum(1 for r in rows if max(r[0], r[1]) > t)
    print()
    print('worst absmax rel-diff %.4f%%   worst mean rel-diff %.4f%%' % (100 * worst_a, 100 * worst_m))
    for t in (0.01, 0.1, 1.0, 5.0, 20.0):
        print('  tensors with max(rel) > %5.2f%% : %d / %d' % (100 * t, n_over(t), len(rows)))
    if bad_nan:
        print()
        print('tensors with nan/inf on either side: %d' % len(bad_nan))
        for r in bad_nan[:6]:
            print('   %-44s cpu(nan=%d inf=%d) vk(nan=%d inf=%d)' % (
                r[2][:44], r[3]['nan'], r[3]['inf'], r[4]['nan'], r[4]['inf']))
    if only_cpu or only_vk:
        print()
        print('only in CPU:', only_cpu[:5])
        print('only in VK :', only_vk[:5])


if __name__ == '__main__':
    main()
