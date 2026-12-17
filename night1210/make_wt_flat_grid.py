# -*- coding: utf-8 -*-
"""Build the flat per-position weight file that masks the '的' padding of grid100_al.txt.

LLAMA_TRAIN_TOKEN_WT_FLAT expects tokens.size() f32 entries; entry gt is the weight written to
the label at absolute position gt (the CE of predicting token gt+1).  For every padding token
at absolute position p we zero entry p-1, so the model is not supervised to predict padding.
Everything else (the record itself) stays 1.0.

Same record-layout logic as make_real_aligned.py: 100 real records padded to L=96 tokens and 3
tail copies of record 0 (only the first of those is ever inside a window).
"""
import os
import re
import subprocess
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOK = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\build-vk\bin\llama-tokenize.exe'
MODEL = os.path.join(ROOT, 'qwen35-08b-f16.gguf')
L = 192


def main():
    orig = open(os.path.join(HERE, 'memo100_grid100.txt'), encoding='utf-8').read()
    parts = orig.split('<|im_start|>user')
    recs = ['<|im_start|>user' + p for p in parts if p.strip()]
    assert len(recs) == 100
    tmp = os.path.join(HERE, '_tmp_wt_grid_check.txt')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(recs))
    p = subprocess.run([TOK, '-m', MODEL, '-f', tmp, '--ids'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    ids = [int(x) for x in re.search(r'\[([\d,\s]+)\]', p.stdout).group(1).split(',')]
    starts = [i for i, x in enumerate(ids) if x == 248045]
    lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [len(ids) - starts[-1]]
    assert len(lens) == 200
    rlens = [lens[2 * i] + lens[2 * i + 1] for i in range(100)]
    print('rlens min/max', min(rlens), max(rlens))

    nrec = 103
    tot = nrec * L
    wt = [1.0] * tot
    zeros = 0
    for i in range(nrec):
        rl = rlens[i] if i < 100 else rlens[0]
        start = i * L
        for k in range(start + rl, start + L):     # pad token positions
            wt[k - 1] = 0.0
            zeros += 1
    out = os.path.join(HERE, 'wt_flat_grid100_al.bin')
    with open(out, 'wb') as f:
        f.write(struct.pack('<%df' % tot, *wt))
    print('wrote', out, 'entries', tot, 'zeros', zeros, '(%.1f%%)' % (100.0 * zeros / tot))
    os.remove(tmp)


if __name__ == '__main__':
    main()
