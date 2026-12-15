# -*- coding: utf-8 -*-
"""Read a permuted-corpus evaluation and report it by ORIGINAL item id (12-13 review).

The permutation separates "some answers are easier to store" from "position 0 / the first record
of the stream is treated specially": in every unpermuted n = 20 run those two coincide (item 0 was
also file position 0), and item 0 was answered correctly in all of them.

  rot12   : rotation by 12  -> original item 12 at position 0, item 0 at position 8
  disp    : explicit order -> item 12 at position 0, items 0-3 dispersed to 3 / 12 / 6 / 19
            (the rotation keeps 0-3 adjacent, so it cannot separate item identity from the
            "adjacent records are trained as a pair" effect; the dispersed order can)

usage: python -I night1210/rot_report.py <tag> <shift|comma-order>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHIFT12 = [12, 13, 14, 15, 16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
DISP = [12, 5, 17, 0, 9, 18, 2, 14, 6, 11, 19, 7, 1, 16, 8, 13, 4, 10, 15, 3]

BASE = [('n20tail_96ep', [0, 1, 2, 3, 9, 16]),
        ('n20tail2_160ep', [0, 2, 6, 9, 10, 11]),
        ('n20rep_160ep', [0, 2, 6, 9, 10, 11]),
        ('n20r16_96ep', [0, 11]),
        ('n20r32_96ep', [0, 1, 2, 3, 4, 7, 9]),
        ('n20rot12_160ep', [0, 1, 2, 3, 8, 19])]


def main():
    tag, spec = sys.argv[1], sys.argv[2]
    p = os.path.join(HERE, 'sng_%s.json' % tag)
    if not os.path.exists(p):
        raise SystemExit('no %s' % p)
    rot = json.load(open(p, encoding='utf-8'))['rows']
    n = len(rot)
    if ',' in spec:
        order = [int(x) for x in spec.split(',')]
    else:
        k = int(spec) % n
        order = list(range(k, n)) + list(range(k))
    assert sorted(order) == list(range(n)), 'not a permutation'

    by_item = {order[pos]: r for pos, r in enumerate(rot)}
    print('%s: single-record greedy outputs, shown by ORIGINAL item id' % tag)
    print(' item | pos | gold | output                       | exact')
    for item in range(n):
        r = by_item[item]
        print('  %2d  | %2d  | %s  | %-28r | %s' % (
            item, order.index(item), r['gold'], r['gen'],
            'OK' if r['gen'] == r['gold'] else ''))
    ok = sorted(i for i, r in by_item.items() if r['gen'] == r['gold'])
    print('correct by original id:', ok, 'count', len(ok))
    print('by file position     :', sorted(order.index(i) for i in ok))
    for t, s in BASE:
        print('  %-16s %s' % (t, s))
    print()
    print('discriminator 1 - position 0: original item %d sits there; %s' % (
        order[0], 'it IS learned  => position 0 helps'
        if by_item[order[0]]['gen'] == by_item[order[0]]['gold']
        else 'it is NOT learned => position 0 confers no advantage'))
    print('discriminator 2 - item 0 at position %d: %s' % (
        order.index(0), 'still learned => item effect'
        if by_item[0]['gen'] == by_item[0]['gold'] else 'now wrong => adjacency/position mattered'))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
