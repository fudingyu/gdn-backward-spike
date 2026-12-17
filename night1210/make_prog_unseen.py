# -*- coding: utf-8 -*-
"""Generate 100 UNSEEN prog records (same template + same parameter ranges as memo100_prog100.txt)
to test whether the masked prog adapter generalises or only memorised the 100 training items.

Reuses gen_prog(rng, ood=False) from gen_ood.py (in-distribution ranges) with a fresh seed and
drops any prompt that duplicates the training corpus.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_ood import gen_prog                      # noqa: E402
from corpus_model import make_record, read_corpus  # noqa: E402


def main():
    train = read_corpus(os.path.join(HERE, 'prog100_al.txt'))[:100]
    train_p = set(p for p, a in train)
    rng = random.Random(20261217)
    out, seen = [], set()
    tries = 0
    while len(out) < 100 and tries < 50000:
        tries += 1
        r = gen_prog(rng, False)
        if r is None:
            continue
        p, a = r
        if p in train_p or p in seen:
            continue
        seen.add(p)
        out.append(make_record(p, a))
    assert len(out) == 100, len(out)
    path = os.path.join(HERE, 'prog100_unseen.txt')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(out))
    print('wrote', path, 'records', len(out), 'tries', tries)
    print('sample:', out[0][:120].replace('\n', ' '))


if __name__ == '__main__':
    main()
