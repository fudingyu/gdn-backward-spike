# -*- coding: utf-8 -*-
"""Split the n=20 items into 'hard' and 'easy' by their per-record answer CE in the training dumps.

This is the zero-code way to ask MemFT's question ("is the budget being spent on the items that
need it?"): if the hard items stay hard when they are the ONLY thing being trained, then
concentration does not help; if they learn, the full-20 run was spreading the budget too thin.

Record layout (16 tokens, labels are the next token): index digits at pos 4-5, answer digits are
predicted at pos 10-12 (record 1) and 26-28 (record 2). Digit token ids are 15+digit.
"""
import json
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    per_iter = defaultdict(dict)      # iter -> pos -> (label, ce)
    for l in open(path, encoding='utf-8'):
        m = re.search(r'iter=(\d+) step=\d+ pos=(\d+) tok=\d+ label=(-?\d+) ce=([-0-9.eE+]+)', l)
        if m:
            per_iter[int(m.group(1))][int(m.group(2))] = (int(m.group(3)), float(m.group(4)))
    return per_iter


def answer_at(d, base):
    labs, ces, ok = [], [], True
    for k in (base + 10, base + 11, base + 12):
        if k not in d:
            ok = False
            break
        lab, ce = d[k]
        if not (15 <= lab <= 24) or ce < 0:
            ok = False
            break
        labs.append(str(lab - 15))
        ces.append(ce)
    return (''.join(labs), sum(ces)) if ok else (None, None)


def main():
    path = os.path.join(HERE, 'tokce_n20tail2_160ep.txt')
    agg = defaultdict(list)
    for it, d in load(path).items():
        for base in (0, 16):
            a, ce = answer_at(d, base)
            if a:
                agg[a].append(ce)
    # dose20 order
    raw = open(os.path.join(HERE, 'dose20.txt'), encoding='utf-8').read()
    parts = [p for p in raw.split('<|im_start|>user') if p.strip()]
    golds = []
    for p in parts:
        m = re.search(r'\n(\d{3})<\|im_end\|>', p)
        golds.append(m.group(1) if m else None)
    rows = []
    for i, g in enumerate(golds):
        v = agg.get(g, [])
        rows.append((i, g, st.median(v) if v else float('inf'), len(v)))
    rows_sorted = sorted([r for r in rows if r[3] > 0], key=lambda r: -r[2])
    print('%-4s %-5s %-8s %s' % ('item', 'gold', 'medCE', 'n'))
    for i, g, m, n in rows_sorted:
        print('%-4d %-5s %-8.3f %d' % (i, g, m, n))
    no_data = [r[0] for r in rows if r[3] == 0]
    if no_data:
        print('no dump samples (excluded from both splits):', no_data)
    hard = sorted(r[0] for r in rows_sorted[:11])
    easy = sorted(r[0] for r in rows_sorted[-7:])
    print('\nhard (11):', hard)
    print('easy (7) :', easy)
    # write corpora, keeping the original relative order
    recs = ['<|im_start|>user' + p for p in parts]
    for name, idx in (('dose20_hard11', hard), ('dose20_easy7', easy)):
        out = ''.join(recs[i] for i in idx)
        open(os.path.join(HERE, name + '.txt'), 'w', encoding='utf-8', newline='\n').write(out)
        print('%s: %d records, %d bytes' % (name, len(idx), len(out.encode('utf-8'))))


if __name__ == '__main__':
    main()
