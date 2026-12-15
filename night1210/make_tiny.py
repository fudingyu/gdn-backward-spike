# -*- coding: utf-8 -*-
"""Write a 10-record slice of the NLL control corpus (used by validate.sh)."""
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from corpus_model import read_corpus, make_record

recs = read_corpus(os.path.join(D, 'nll120_real.txt'))[:10]
out = os.path.join(D, 'v_tiny.txt')
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    for p, a in recs:
        f.write(make_record(p, a))
print('wrote %s (%d records, %d bytes)' % (out, len(recs), os.path.getsize(out)))
