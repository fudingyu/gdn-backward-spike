# -*- coding: utf-8 -*-
"""Build a n=200 zero-shared-character-key corpus (Gemini question 6, priority 3).

Layout: first 100 records = night1210/digit16_uniq.txt verbatim (same keys/answers),
then 100 new records with 200 brand-new single-token CJK characters as key (no character
is shared anywhere in the 200 keys = 400 distinct chars), then 3 filler records (16-token,
the same filler strings as Round 21) as tail dummies so the window formula
ndata = (T - ctx - 1) // stride = 200 covers all 200 real records as clean starts.

Validation: every 8-token chunk of the tokenizer stream (== 16-token record) is checked.
If a char merges with a neighbour, the script replaces that record's chars and retries.
"""
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOK = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\build-vk\bin\llama-tokenize.exe'
MODEL = os.path.join(ROOT, 'qwen35-08b-f16.gguf')
OUT = os.path.join(HERE, 'digit16_uniq200.txt')
TMP = os.path.join(HERE, '_tmp_uniq200_check.txt')

TEMPLATE = '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n'
FILL = [
    '<|im_start|>user\n今天外面的天气怎么样呢<|im_end|>\n<|im_start|>assistant\n晴朗<|im_end|>\n',
    '<|im_start|>user\n请问苹果一般是什么颜色的<|im_end|>\n<|im_start|>assistant\n红色<|im_end|>\n',
    '<|im_start|>user\n请问长江是一条什么样的河<|im_end|>\n<|im_start|>assistant\n河流<|im_end|>\n',
]


def chunk_lens(text):
    """Write text to TMP, tokenize with llama-tokenize, return chunk lengths split at
    <|im_start|> (id 248045).  Every record gives two chunks (user half and assistant half);
    for a valid 16-token record both are 8 tokens."""
    with open(TMP, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    p = subprocess.run([TOK, '-m', MODEL, '-f', TMP, '--ids'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    m = re.search(r'\[([\d,\s]+)\]', p.stdout)
    ids = [int(x) for x in m.group(1).split(',')]
    starts = [i for i, x in enumerate(ids) if x == 248045]
    lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [len(ids) - starts[-1]]
    return lens


def main():
    base = open(os.path.join(HERE, 'digit16_uniq.txt'), encoding='utf-8').read()
    recs = ['<|im_start|>user' + x for x in base.split('<|im_start|>user') if x.strip()]
    assert len(recs) == 100, len(recs)
    keys = [re.search(r'user\n(.*?)<\|im_end\|>', r).group(1) for r in recs]
    answers = [re.search(r'assistant\n(.*?)<\|im_end\|>', r).group(1) for r in recs]
    assert all(k.startswith('题') and len(k) == 3 for k in keys), keys[:3]
    used_chars = set(c for k in keys for c in k[1:])
    assert len(used_chars) == 200
    used_ans = set(answers)

    rng = random.Random(20261215)
    # single-CJK-token vocabulary (byte-level BPE: decode the GPT-2 style byte alphabet first)
    import gguf
    def bytes_to_unicode():
        bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
        cs = bs[:]; n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        return dict(zip(bs, [chr(c) for c in cs]))
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    gr = gguf.GGUFReader(MODEL)
    toks = gr.fields['tokenizer.ggml.tokens'].contents()
    single = []
    for t in toks:
        try:
            s = bytes(u2b[ch] for ch in t).decode('utf-8')
        except Exception:
            continue
        if len(s) == 1 and 0x4E00 <= ord(s) <= 0x9FA0 and s not in used_chars:
            single.append(s)
    single = sorted(set(single))
    rng.shuffle(single)
    pool = single
    print('single-CJK-token vocab available:', len(pool))
    avail_ans = ['%03d' % i for i in range(1000) if '%03d' % i not in used_ans]
    rng.shuffle(avail_ans)

    # build the 100 new records
    chars = list(pool[:200])
    newrecs = []
    for i in range(100):
        k = '题' + chars[2 * i] + chars[2 * i + 1]
        newrecs.append(TEMPLATE % (k, avail_ans[i]))

    # validate + repair: any record whose two chunks are not 8 tokens gets new chars
    cursor = 200
    for attempt in range(30):
        text = ''.join(recs) + ''.join(newrecs) + ''.join(FILL)
        lens = chunk_lens(text)
        bad = []
        for i in range(100):
            # record i's chunks are at index 200 + 2i and 200 + 2i + 1 (first 100 records = 200 chunks)
            if lens[200 + 2 * i] != 8 or lens[200 + 2 * i + 1] != 8:
                bad.append(i)
        if not bad:
            break
        print('attempt %d: %d bad new records -> replacing chars' % (attempt, len(bad)))
        for i in bad:
            chars[2 * i] = pool[cursor]; cursor += 1
            chars[2 * i + 1] = pool[cursor]; cursor += 1
            k = '题' + chars[2 * i] + chars[2 * i + 1]
            newrecs[i] = TEMPLATE % (k, avail_ans[i])
    else:
        raise SystemExit('could not build a clean corpus')

    lens = chunk_lens(text)
    assert len(lens) == 2 * 203, len(lens)
    assert all(x == 8 for x in lens[:400]), [x for x in lens[:400] if x != 8][:20]
    assert lens[400:] == [10, 6, 10, 6, 10, 6], lens[400:]  # the 3 filler tails are also 16-token records

    recs_all = recs + newrecs + FILL
    text = ''.join(recs_all)
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print('wrote', OUT, 'records', len(recs_all), 'bytes', len(text.encode('utf-8')))
    print('new keys sample:', ['题' + chars[2 * i] + chars[2 * i + 1] for i in range(3)])
    print('new answers sample:', avail_ans[:5])
    # cross-check: no char appears in more than one key among all 200
    allkeys = keys + ['题' + chars[2 * i] + chars[2 * i + 1] for i in range(100)]
    cc = {}
    for k in allkeys:
        for c in k[1:]:
            cc[c] = cc.get(c, 0) + 1
    print('distinct chars in 200 keys:', len(cc), 'max count:', max(cc.values()))


if __name__ == '__main__':
    main()
