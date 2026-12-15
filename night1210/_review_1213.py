# -*- coding: utf-8 -*-
"""Review helper (12-13): re-read every sng_<tag>.json the Round 5-9 report cites and print
what the summary table hides -- per-record greedy outputs, derailed generations, the modal
output, and which records are exact in each run.

usage: python -I night1210/_review_1213.py
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TAGS = [
    'base', 'a2mask_8ep', 'copy100_lr1e5_8ep',
    'n100tail_32ep', 'n100tail2_64ep',
    'n5tail_96ep', 'n20tail_96ep', 'n20tail2_160ep', 'dose20_128ep',
    'n20r16_96ep', 'n20r32_96ep', 'n50tail2_96ep',
    'arith64', 'arith96',
]
CORPUS = {
    'base': 'digit16.txt', 'a2mask_8ep': 'digit16.txt', 'copy100_lr1e5_8ep': 'copy100.txt',
    'n100tail_32ep': 'digit16.txt', 'n100tail2_64ep': 'digit16.txt',
    'n5tail_96ep': 'dose5.txt', 'n20tail_96ep': 'dose20.txt', 'n20tail2_160ep': 'dose20.txt',
    'dose20_128ep': 'dose20.txt', 'n20r16_96ep': 'dose20.txt', 'n20r32_96ep': 'dose20.txt',
    'n50tail2_96ep': 'dose50.txt', 'arith64': 'arith16.txt', 'arith96': 'arith16.txt',
}
ANS = re.compile(r'^[0-9]{3}$')


def records(path):
    t = open(path, encoding='utf-8').read()
    qs = re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', t, flags=re.S)
    a = re.findall(r'<\|im_start\|>assistant\n(.*?)<\|im_end\|>', t, flags=re.S)
    return qs, a


def load(tag):
    p = os.path.join(HERE, 'sng_%s.json' % tag)
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def main():
    exact_sets = {}
    for tag in TAGS:
        d = load(tag)
        if d is None:
            print('%-18s (no file)' % tag)
            continue
        qs, gold = records(os.path.join(HERE, CORPUS[tag]))
        s = {r['label']: r for r in d['summary']}
        one = s['single record']
        rows = d['rows']
        n = len(rows)
        cnt = collections.Counter(gold)
        base_calc = max(cnt.values()) if cnt else 0
        ok = [r['i'] for r in rows if r['gen'] == gold[r['i']]]
        derailed = [r['i'] for r in rows if not ANS.match(r['gen'].strip())]
        modal, modal_k = collections.Counter(r['gen'] for r in rows).most_common(1)[0]
        stops = dict(collections.Counter(r['stop'] for r in rows))
        exact_sets[tag] = set(ok)
        ctx = s.get('one record before it', {})
        print('%-18s n=%-3d corpus_records=%-3d distinct_gold=%-3d baseline(json)=%s baseline(recalc)=%d' % (
            tag, n, len(gold), len(cnt), one.get('baseline'), base_calc))
        print('   single: exact=%d ans_nll=%.3f per_pos=%s term=%.3f | ctx: ans_nll=%.3f' % (
            one['exact'], one['ans_nll'], ['%.2f' % v for v in one['per_pos']], one['term_nll'],
            ctx.get('ans_nll', float('nan'))))
        print('   exact at: %s' % ok)
        print('   derailed generations (not a 3-digit answer): %d %s' % (len(derailed), derailed))
        print('   modal gen %r x%d | stops %s' % (modal[:40], modal_k, stops))
        if n <= 20:
            for r in rows:
                g = gold[r['i']]
                mark = 'OK ' if r['gen'] == g else '.. '
                print('     %s%s -> gold %s | gen %-28r nll %s' % (
                    mark, qs[r['i']], g, r['gen'][:28], ['%.2f' % v for v in r['ans']]))
        elif len(ok) < n and tag in ('arith64', 'arith96', 'n50tail2_96ep'):
            for r in rows:
                g = gold[r['i']]
                if r['gen'] != g:
                    print('     .. %s -> gold %s | gen %r nll %s stop %s' % (
                        qs[r['i']], g, r['gen'][:40], ['%.3f' % v for v in r['ans']], r['stop']))
        print()

    print('== overlap of the exact sets among the n=20 runs (same 20 records) ==')
    for a in ['n20tail_96ep', 'n20tail2_160ep', 'dose20_128ep', 'n20r16_96ep', 'n20r32_96ep']:
        print('%-16s %s' % (a, sorted(exact_sets.get(a, []))))
    common = set.intersection(*[exact_sets[t] for t in
                                ['n20tail_96ep', 'n20tail2_160ep', 'n20r16_96ep', 'n20r32_96ep']])
    print('in all four scheduled runs:', sorted(common))
    union = set.union(*[exact_sets[t] for t in
                        ['n20tail_96ep', 'n20tail2_160ep', 'n20r16_96ep', 'n20r32_96ep']])
    print('in any of the four  :', sorted(union), 'count', len(union))


if __name__ == '__main__':
    main()
