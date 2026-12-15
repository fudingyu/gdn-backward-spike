# -*- coding: utf-8 -*-
"""12-14 review: re-read every sng_<tag>.json of the long runs and print what the summary hides.

For each run: exact / constant baseline / answer NLL, then the same restricted to the correct and
to the wrong records (is a wrong record "not stored" or "stored but confidently wrong"?), how many
of the three digits are right per wrong record, and the single-record vs with-context exact.

usage: python -I night1210/_review_1214.py tag [tag ...]
"""
import collections
import json
import math
import os
import sys

LN10 = math.log(10)


def num(v):
    return '%.3f' % v if isinstance(v, (int, float)) and v == v else '-'


def load(tag):
    p = 'night1210/sng_%s.json' % tag
    d = json.load(open(p, encoding='utf-8'))
    return d


def stats(rows):
    n = len(rows)
    ok = [r for r in rows if r['gen'] == r['gold']]
    bad = [r for r in rows if r['gen'] != r['gold']]
    ans = [sum(r['ans']) for r in rows]
    mean = sum(ans) / n if n else float('nan')

    def m(xs):
        return sum(xs) / len(xs) if xs else float('nan')
    digits = collections.Counter()
    for r in bad:
        k = sum(a == b for a, b in zip(r['gen'], r['gold']))
        digits[k] += 1
    # constant baseline: most frequent gold vs most frequent generation
    golds = collections.Counter(r['gold'] for r in rows)
    base = max(golds.values()) if golds else 0
    stops = collections.Counter(r.get('stop') for r in rows)
    return dict(n=n, exact=len(ok), base=base, nll=mean, nll_ok=m([sum(r['ans']) for r in ok]),
                nll_bad=m([sum(r['ans']) for r in bad]), digits=digits, stops=stops, bad=bad,
                per_pos_bad=[m([r['ans'][p] for r in bad]) for p in range(3)] if bad else None,
                per_pos_ok=[m([r['ans'][p] for r in ok]) for p in range(3)] if ok else None)


def main():
    tags = sys.argv[1:]
    for tag in tags:
        d = load(tag)
        print('=' * 100)
        for s in d['summary']:
            print('%s [%s]: n=%s exact=%s baseline=%s ans_nll=%s term_nll=%s per_pos=%s' % (
                tag, s['label'], s['n'], s['exact'], s.get('baseline'), num(s['ans_nll']),
                num(s['term_nll']), ' / '.join(num(v) for v in s['per_pos'])))
        rows = d['rows']
        st = stats(rows)
        print('  constant baseline (most frequent gold) = %d/%d' % (st['base'], st['n']))
        print('  answer NLL: all %.3f | correct records %.3f (n=%d) | wrong records %.3f (n=%d)' % (
            st['nll'], st['nll_ok'], st['exact'], st['nll_bad'], st['n'] - st['exact']))
        if st['per_pos_bad']:
            print('  wrong records, per position NLL: %s  (ln10 = %.3f)' % (
                ' / '.join('%.3f' % v for v in st['per_pos_bad']), LN10))
            print('  wrong records, digits right: ' + ', '.join(
                '%d digit(s): %d' % (k, v) for k, v in sorted(st['digits'].items(), reverse=True)))
        print('  stop types: %s' % dict(st['stops']))
        if len(st['bad']) <= 24:
            for r in sorted(st['bad'], key=lambda r: r['i']):
                print('    #%03d gold=%s gen=%s ans=%s stop=%s' % (
                    r['i'], r['gold'], r['gen'], ' / '.join('%.2f' % a for a in r['ans']), r['stop']))
        else:
            hi = sorted(st['bad'], key=lambda r: -sum(r['ans']))[:6]
            print('    most confidently wrong: ' + '; '.join(
                '#%d %s->%s %.1f' % (r['i'], r['gold'], r['gen'], sum(r['ans'])) for r in hi))
            conf = sum(1 for r in st['bad'] if sum(r['ans']) > 3 * LN10)
            print('    wrong with sum NLL > 3*ln10 (more confident than blind): %d/%d' % (conf, len(st['bad'])))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
