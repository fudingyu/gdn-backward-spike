# -*- coding: utf-8 -*-
"""Strict memorisation scorer: is the generated text exactly the gold answer?

Used for the short-index control (memo100_idx), where the prompt no longer carries the task so
the semantic scorers cannot run. Exact string equality after stripping is the right criterion
for "did the adapter store this record".
"""
import argparse
import json
import re
import sys


def norm(s):
    return re.sub(r'\s+', ' ', (s or '').strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jsonl', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.jsonl, encoding='utf-8') if l.strip()]
    per = {}
    for r in rows:
        f = r['family']
        d = per.setdefault(f, [0, 0])
        d[1] += 1
        if norm(r.get('gen')) == norm(r['gold']):
            d[0] += 1
    tot_ok = sum(v[0] for v in per.values())
    tot = sum(v[1] for v in per.values())
    out = dict(jsonl=args.jsonl, n=tot, ok=tot_ok, acc=tot_ok / tot if tot else 0.0,
               families={k: dict(ok=v[0], n=v[1], acc=v[0] / v[1] if v[1] else 0.0)
                         for k, v in per.items()})
    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('EXACT-STRING memorisation: %.3f (%d/%d)' % (out['acc'], out['ok'], out['n']))
    for k, v in sorted(out['families'].items()):
        print('   %-5s %d/%d = %.2f' % (k, v['ok'], v['n'], v['acc']))


if __name__ == '__main__':
    main()
