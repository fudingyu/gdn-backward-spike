# -*- coding: utf-8 -*-
"""One table for every eval_adapter.sh result (night1210/sng_*.json).

Reads only result files, so the numbers in the report are never hand-copied. Both evaluation
conditions are shown side by side whenever a tag was scored with --ctx:
  single  the record alone (deployment condition)
  +1 ctx  one predecessor record before it (what packed training mostly sees)

Usage:  python -I summarize_sng.py [--tags a1,a2,...]
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='')
    args = ap.parse_args()
    want = set(args.tags.split(',')) if args.tags else None
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, 'sng_*.json'))):
        tag = os.path.basename(p)[4:-5]
        if want is not None and tag not in want:
            continue
        try:
            d = json.load(open(p, encoding='utf-8'))
        except (OSError, ValueError):
            continue
        rows[tag] = {s['label']: s for s in d.get('summary', [])}

    hdr = ('%-17s | %-38s | %-38s' % ('tag', 'single record (deployment)', 'one record before it'))
    print(hdr)
    print('-' * len(hdr))
    print('%-17s | %-9s %-11s %-9s %-6s | %-9s %-11s %-9s %-6s' % (
        '', 'exact', 'baseline', 'ansNLL', 'tok1-3', 'exact', 'baseline', 'ansNLL', 'tok1-3'))
    for tag in (sorted(rows, key=lambda t: (t != 'base', t))):
        s, c = rows[tag].get('single record'), rows[tag].get('one record before it')

        def cell(x):
            if not x:
                return '%-9s %-11s %-9s %-6s' % ('-', '-', '-', '-')
            ex = '%d/%d' % (x['exact'], x['n']) if x.get('exact') is not None else '-'
            bl = '%d' % x['baseline'] if x.get('baseline') is not None else '-'
            pt = '/'.join('%.1f' % v for v in x['per_pos'][:3])
            fk = '' if x.get('forced_ok', x['n']) == x['n'] else '(%d ok)' % x.get('forced_ok', 0)
            return '%-9s %-11s %-9s %-6s' % (ex, bl, '%.2f%s' % (x['ans_nll'], fk), pt)
        print('%-17s | %s | %s' % (tag, cell(s), cell(c)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
