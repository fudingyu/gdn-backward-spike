# -*- coding: utf-8 -*-
"""Distribution of per-record answer CE at the end of training, from a TOKCE dump (12-13 review).

Why: exact-match says 6/20, but that alone cannot tell "nothing is stored for the other 14" from
"partly stored, argmax won't commit".  The three answer digits of a record sit at slots off+11,
off+12, off+13 (off = 0 for the record at the window start, 16 for the record with context); the
sum of their CE is that record's answer loss.  ln(1000) = 6.91 is "uniform over all 3-digit
strings", 3*ln(10) = 6.91 as well (each digit uniform).

usage: python -I night1210/item_ce.py night1210/tokce_<tag>.txt [k=8]
"""
import collections
import os
import re
import sys

ROW = re.compile(r'iter=(\d+) step=(\d+) pos=(\d+) tok=(-?\d+) label=(-?\d+) ce=([-\d.]+) argmax=(-?\d+)')


def main():
    path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dumps = collections.OrderedDict()
    for line in open(path, encoding='utf-8', errors='replace'):
        m = ROW.search(line)
        if not m:
            continue
        it, step, pos, _tok, lab, ce, _am = m.groups()
        if int(lab) < 0:
            continue
        dumps.setdefault((int(it), int(step)), {})[int(pos)] = float(ce)
    keys = list(dumps)
    if not keys:
        raise SystemExit('no labelled tokens in %s' % path)
    print('%s: %d dumps, last %d used' % (os.path.basename(path), len(keys), min(k, len(keys))))
    for off, name in ((0, 'clean start'), (16, 'with context')):
        vals = []
        for key in keys[-k:]:
            d = dumps[key]
            if off + 13 not in d:
                continue
            vals.append(sum(d[off + p] for p in (11, 12, 13)))
        if not vals:
            print('  %-13s (no labelled record at slot %d)' % (name, off))
            continue
        vals.sort()
        near = sum(1 for v in vals if v > 6.0)
        print('  %-13s n=%d  min %.2f  median %.2f  max %.2f  | >6.0 (near 3-digit chance): %d  | <2.0: %d' % (
            name, len(vals), vals[0], vals[len(vals) // 2], vals[-1], near,
            sum(1 for v in vals if v < 2.0)))
        print('      sorted: ' + ' '.join('%.2f' % v for v in vals))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
