# -*- coding: utf-8 -*-
"""Build record-aligned corpora for the aligned-training experiments and the capacity ladder.

Why: the packed stream (c=256, stride 128) starts a window at an arbitrary token offset, so a
record almost never sits at position 0 of a sequence with nothing before it - the exact
condition every single-record evaluation uses (9.24 vs 4.85 nats/record on the same adapter).
With every record exactly 16 tokens and c=32 (stride 16), each training sample is
  [ record i | record i+1 ]
so record i is a clean chat start (deployment condition) and record i+1 is the same record
with one record of context (the packed condition). Both are measured, neither is a surprise.

Record template (token ids, verified against the server tokenizer):
  <|im_start|> user \n 题 D D <|im_end|> \n <|im_start|> assistant \n D D D <|im_end|> \n  = 16

Ladder: the first n records of the digit mapping (n in --ladder), repeated cyclically up to
--total records so every run has the same number of optimizer steps per epoch, and consecutive
records always differ (a record never sees its own answer in its context).

Usage:
  python -I make_aligned.py            # writes night1210/digit16.txt + ladder_n*.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corpus_model import read_corpus

TEMPLATE = '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n'


def rec_id_text(i):
    return '题%02d' % i


def write(path, recs):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for p, a in recs:
            f.write(TEMPLATE % (p, a))
    return path


def main():
    src = read_corpus(os.path.join(HERE, 'memo100_digit.txt'))
    assert len(src) == 100, len(src)
    # zero-padded indices -> every record is exactly 16 tokens
    full = [(rec_id_text(i), a.strip()) for i, (p, a) in enumerate(src)]
    assert all(p.startswith('题') for p, a in src)
    out = [write(os.path.join(HERE, 'digit16.txt'), full)]
    # copy control: the answer is the record's own index (题47 -> 047). Same tokens, same length,
    # same record count as digit16; the only difference is that the prompt->answer relation is a
    # copy (a circuit the base model has) instead of an arbitrary lookup (a circuit it does not).
    out.append(write(os.path.join(HERE, 'copy100.txt'), [(rec_id_text(i), '0%02d' % i) for i in range(100)]))
    for n in (2, 5, 10, 30):
        base = full[:n]
        recs = [base[k % n] for k in range(100)]
        out.append(write(os.path.join(HERE, 'ladder_n%d.txt' % n), recs))
    for p in out:
        data = open(p, 'rb').read()
        print('%-28s bytes=%6d records=%4d records16=%s' % (
            os.path.basename(p), len(data), data.count(b'<|im_start|>user'),
            len(data) % 1 == 0))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
