# -*- coding: utf-8 -*-
"""Pad the real-task corpora to fixed record length so the aligned recipe (ctx = 2 * L,
stride = L) gives every record a clean start, then append 3 tail dummies (Bug 2).

prog100  max record 85  tokens -> L=96  (ctx=192)
grid100  max record 184 tokens -> L=192 (ctx=384)

Padding = repeated single token U+7684 ('的', one token each, see the tokenizer test).
The padded record is [user turn][assistant turn][padding].  Validation: tokenize the final
corpus, split at <|im_start|>, every record's two chunks must sum to exactly L.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOK = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\build-vk\bin\llama-tokenize.exe'
MODEL = os.path.join(ROOT, 'qwen35-08b-f16.gguf')
PAD = '的'

JOBS = [
    ('memo100_prog100.txt', 96, 'prog100_al.txt'),
    ('memo100_grid100.txt', 192, 'grid100_al.txt'),
]


def tok_ids_file(path):
    p = subprocess.run([TOK, '-m', MODEL, '-f', path, '--ids'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    m = re.search(r'\[([\d,\s]+)\]', p.stdout)
    ids = [int(x) for x in m.group(1).split(',')]
    starts = [i for i, x in enumerate(ids) if x == 248045]
    lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [len(ids) - starts[-1]]
    return ids, lens


def main():
    for src, L, dst in JOBS:
        raw = open(os.path.join(HERE, src), encoding='utf-8').read()
        # split records at <|im_start|>user
        parts = raw.split('<|im_start|>user')
        recs = ['<|im_start|>user' + p for p in parts if p.strip()]
        assert len(recs) == 100, (src, len(recs))
        # measure each original record's token length
        tmp = os.path.join(HERE, '_tmp_real_check.txt')
        with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(recs))
        _, lens = tok_ids_file(tmp)
        assert len(lens) == 200, (src, len(lens))
        rlens = [lens[2 * i] + lens[2 * i + 1] for i in range(100)]
        print('%s: token len min/med/max %d/%d/%d -> pad to L=%d' % (
            src, min(rlens), sorted(rlens)[50], max(rlens), L))
        assert max(rlens) <= L
        # pad each record with '的' tokens
        padded = []
        for r, rl in zip(recs, rlens):
            padded.append(r + PAD * (L - rl))
        # validate the padded records
        tmp2 = os.path.join(HERE, '_tmp_real_check2.txt')
        with open(tmp2, 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(padded))
        _, lens2 = tok_ids_file(tmp2)
        assert len(lens2) == 200, len(lens2)
        bad = [i for i in range(100) if lens2[2 * i] + lens2[2 * i + 1] != L]
        print('  padded records with wrong token length:', len(bad))
        if bad:
            for i in bad[:5]:
                print('   rec', i, lens2[2 * i], lens2[2 * i + 1], 'target', L)
            # retry that record with a different simple pad (try '木' or adjust by +/-)
            raise SystemExit('padding mismatch')
        # append 3 tail dummies (copies of padded rec 0); keeps all 100 real records clean-start
        out = padded + [padded[0]] * 3
        text = ''.join(out)
        op = os.path.join(HERE, dst)
        with open(op, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        # validate final file
        _, lf = tok_ids_file(op)
        assert len(lf) == 206, len(lf)
        assert all(lf[2 * i] + lf[2 * i + 1] == L for i in range(103)), [i for i in range(103) if lf[2*i]+lf[2*i+1] != L][:5]
        print('  wrote %s records=103 (100 real + 3 tail) tokens/record=%d total=%d' % (dst, L, 103 * L))
        assert len(text.encode('utf-8')) > 0


if __name__ == '__main__':
    main()
