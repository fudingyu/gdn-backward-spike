# -*- coding: utf-8 -*-
"""Per-record-position breakdown of a TOKCE dump for the n = 2 corpora (16-token records).
For every record slot j in the sample: index digit, gold third digit, NLL of the third digit,
NLL of the second digit, terminator NLL, argmax of the third digit - averaged over the LAST k dumps."""
import collections
import re
import sys

CE = re.compile(r'TOKCE iter=(\d+) step=(\d+) pos=(\d+) tok=(-?\d+) label=(-?\d+) ce=(\S+) argmax=(-?\d+)')
dump = collections.defaultdict(dict)
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    m = CE.match(line)
    if m:
        dump[int(m.group(1))][int(m.group(3))] = (int(m.group(4)), int(m.group(5)), m.group(6), int(m.group(7)))
last = int(sys.argv[2]) if len(sys.argv) > 2 else 4
its = sorted(dump)
rec = 16
nrec = len(dump[its[0]]) // rec
print('| slot | 题号末位 | 第3位应为 | 第2位 NLL | 第3位 NLL | 第3位 argmax | 终止符 NLL |')
print('|---|---|---|---|---|---|---|')
for j in range(nrec):
    acc = collections.defaultdict(list)
    am = collections.Counter()
    idx = lab2 = None
    for it in its[-last:]:
        r = dump[it]
        base = j * rec
        idx = r[base + 5][0] - 15
        lab2 = r[base + 12][1] - 15
        am[r[base + 12][3] - 15] += 1
        for key, pos in (('d1', 10), ('d2', 11), ('d3', 12), ('end', 13), ('idx', 4)):
            x = r[base + pos][2]
            try:
                acc[key].append(float(x))
            except ValueError:
                pass
    mean = lambda k: (sum(acc[k]) / len(acc[k])) if acc[k] else float('nan')   # noqa: E731
    print('| %d | %d | %d | %.3f | %.3f | %s | %.3f |' % (j, idx, lab2, mean('d2'), mean('d3'), dict(am), mean('end')))
