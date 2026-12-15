# -*- coding: utf-8 -*-
"""Build the static MemFT-OT weight table (100 records x 16 positions) from the phase-1 dumps.

For every (record, position) that the phase-1 dumps actually sampled, take the mean answer-region
CE; w = 0 if the mean CE is below ln2 (i.e. the model is already past the p>0.5 threshold there),
else 1. Positions never sampled stay at 1.

Record identity comes from the index digits in the dump itself (tok at local positions 4,5; ids
15..24 are '0'..'9'), so this does not depend on knowing the shuffle order.
"""
import math
import os
import re
import struct
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
L2 = math.log(2)
SRC = os.path.join(HERE, 'tokce_n20tail2_160ep.txt')
OUT = os.path.join(HERE, 'wt_memft_n20.bin')
REPORT = os.path.join(HERE, 'wt_memft_n20.txt')


def main():
    per_iter = defaultdict(dict)
    for l in open(SRC, encoding='utf-8'):
        m = re.search(r'iter=(\d+) step=\d+ pos=(\d+) tok=(\d+) label=(-?\d+) ce=([-0-9.eE+]+)', l)
        if m:
            per_iter[int(m.group(1))][int(m.group(2))] = (int(m.group(3)), float(m.group(5)))

    acc = defaultdict(list)          # (rec, loc) -> [ce...]
    for it, d in per_iter.items():
        for base in (0, 16):
            if (base + 5) not in d:
                continue
            d1 = d[base + 4][0]
            d2 = d[base + 5][0]
            if not (15 <= d1 <= 24 and 15 <= d2 <= 24):
                continue
            rec = (d1 - 15) * 10 + (d2 - 15)
            for loc in range(16):
                if (base + loc) not in d:
                    continue
                ce = d[base + loc][1]
                if ce >= 0:
                    acc[(rec, loc)].append(ce)

    tab = [1.0] * (100 * 16)
    masked = 0
    lines = []
    for rec in range(20):
        row = []
        for loc in range(16):
            v = acc.get((rec, loc), [])
            if v:
                mean = sum(v) / len(v)
                if mean < L2:
                    tab[rec * 16 + loc] = 0.0
                    masked += 1
                row.append('%5.2f' % mean)
            else:
                row.append('  1.0')
        lines.append('rec %02d: %s' % (rec, ' '.join(row)))
    open(OUT, 'wb').write(struct.pack('<1600f', *tab))
    with open(REPORT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('static MemFT-OT mask from %s\n' % os.path.basename(SRC))
        f.write('mean CE per (record, position); w=0 where mean < ln2=%.3f\n' % L2)
        f.write('\n'.join(lines) + '\n')
        f.write('\npositions masked (w=0): %d of %d sampled entries\n' % (masked, sum(len(v) for v in acc.values())))
    print('wrote', OUT, os.path.getsize(OUT), 'bytes;  masked entries:', masked)


if __name__ == '__main__':
    main()
