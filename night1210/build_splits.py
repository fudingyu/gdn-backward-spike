# -*- coding: utf-8 -*-
"""Build a record-aligned train/heldout split of the SFT corpus.

Why this exists
---------------
The eval slice used by every prior experiment (data_sft_w800_1600.txt) is a BYTE
SUBSTRING of the training corpus data_sft_v8.txt (offset 226419, len 226419), and the
training runs all used data_sft_v8.txt. So every "held-out" number in
REPORT-1122 (0.765 / 0.573 / 0.50650) was in-sample training loss, not generalization.

This script splits at RECORD boundaries and writes two self-contained files. Because
each file is tokenized independently, a 256-token window can never contain tokens from
both files, so the split is leak-free even with the 128-token (50%) window overlap.

Interleaved (every 5th record held out) rather than contiguous, so both halves cover the
whole corpus - all three task families and all parameter regions. A contiguous split
would make "generalization" mostly a measure of region specialization, which is a
different (and already understood) failure mode.

Usage:
  python -I build_splits.py [--src data_sft_v8.txt] [--outdir night1210] [--mod 5]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import read_corpus, make_record, family


def write_records(path, recs):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for p, a in recs:
            f.write(make_record(p, a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data_sft_v8.txt')
    ap.add_argument('--outdir', default='night1210')
    ap.add_argument('--mod', type=int, default=5, help='hold out records with index %% mod == 0')
    args = ap.parse_args()

    recs = read_corpus(args.src)
    train = [(p, a) for i, (p, a) in enumerate(recs) if i % args.mod != 0]
    hold = [(p, a) for i, (p, a) in enumerate(recs) if i % args.mod == 0]

    os.makedirs(args.outdir, exist_ok=True)
    tr_path = os.path.join(args.outdir, 'train%d.txt' % (100 - 100 // args.mod))
    ho_path = os.path.join(args.outdir, 'holdout%d.txt' % (100 // args.mod))
    write_records(tr_path, train)
    write_records(ho_path, hold)

    def fam_counts(rs):
        c = {}
        for p, _ in rs:
            c[family(p)] = c.get(family(p), 0) + 1
        return c

    print('source records : %d (%d chars)' % (len(recs), sum(len(p) + len(a) + 40 for p, a in recs)))
    print('train          : %d -> %s  %s' % (len(train), tr_path, fam_counts(train)))
    print('heldout        : %d -> %s  %s' % (len(hold), ho_path, fam_counts(hold)))
    print('byte overlap   : %d (must be 0)' % len(set(x for r in train for x in r) & set(x for r in hold for x in r)))


if __name__ == '__main__':
    main()
