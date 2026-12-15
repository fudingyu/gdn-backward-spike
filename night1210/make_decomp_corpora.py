# -*- coding: utf-8 -*-
"""Build the three corpora for the length/variety decomposition (S3j).

The floor test (index prompt + constant "OK") proved the pipeline can learn *something*
(loss 0.039). The idx test (index prompt + 100 real answers) floored at 0.326. Those two
differ in TWO ways at once - variety AND answer length - so they cannot say which matters.

This builds the missing rungs:

  memo100_digit.txt    index prompt -> 100 ARBITRARY 3-digit answers (~1-2 tokens each)
                       Arbitrary matters: "題N -> N" would be a copy task, not memorisation.
                       So the answer is a fixed-seed permutation of the index.

  memo100_prog100.txt  the first 100 program-trace records of train80 (answer ~3.5 tokens)
  memo100_grid100.txt  the first 100 grid-nav records of train80 (answer ~25 tokens)

prog100 vs grid100 isolates ANSWER LENGTH with the real prompt and the real task format.
digit vs floor isolates VARIETY at (roughly) constant length.
"""
import os
import random
import sys

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from corpus_model import read_corpus, make_record, family

rng = random.Random(20261211)

# --- digit: arbitrary permutation mapping, short answers -------------------------------
n = 100
perm = list(range(n))
rng.shuffle(perm)
# make sure it is not accidentally near-identity (which would look like a copy task)
assert sum(1 for i in range(n) if perm[i] == i) < 5, 'permutation too close to identity'
out = [make_record('题%d' % i, '%03d' % perm[i]) for i in range(n)]
p = os.path.join(D, 'memo100_digit.txt')
open(p, 'w', encoding='utf-8', newline='\n').write(''.join(out))
print('%-26s %3d recs  %6d bytes' % ('memo100_digit.txt', n, os.path.getsize(p)))

# --- prog100 / grid100: same corpus, one family, real prompts ---------------------------
tr = read_corpus(os.path.join(D, 'train80.txt'))
by = {}
for pr, an in tr:
    by.setdefault(family(pr), []).append((pr, an))
for fam, name in (('prog', 'memo100_prog100.txt'), ('grid', 'memo100_grid100.txt')):
    items = by[fam][:100]
    assert len(items) == 100, 'not enough %s records' % fam
    p = os.path.join(D, name)
    open(p, 'w', encoding='utf-8', newline='\n').write(''.join(make_record(a, b) for a, b in items))
    alen = sum(len(b) for _, b in items) / len(items)
    print('%-26s %3d recs  %6d bytes  mean answer %.1f chars' % (name, len(items), os.path.getsize(p), alen))
