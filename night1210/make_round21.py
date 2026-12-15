# -*- coding: utf-8 -*-
"""Two corpus-only fixes for the n=100 lookup task (Round 21).

Both keep the 16-tokens-per-record layout that run_aligned.sh / eval_adapter.sh rely on.

A. "filler" (fixes the training/deployment mismatch):
     after every item insert an unrelated 16-token record, and add one at the very end, so that
     every item is the FIRST record of some window (seen alone) and the last item is no longer
     "context-only". Windows are still [record i | record i+1] with stride 1, so half of the
     windows are [item | filler] and half [filler | item].

B. "apart keys" (tests the crosstalk hypothesis):
     keys "题00".."题99" differ by one digit, and wrong answers land on neighbours. Replace the key
     with a two-character word whose characters are far apart in the token id space, one per item,
     fixed permutation so it is not a copy of the index order. Answers unchanged.
"""
import random
import re

HERE = 'night1210/'
FILL = [
    '<|im_start|>user\n今天外面的天气怎么样呢<|im_end|>\n<|im_start|>assistant\n晴朗<|im_end|>\n',
    '<|im_start|>user\n请问苹果一般是什么颜色的<|im_end|>\n<|im_start|>assistant\n红色<|im_end|>\n',
    '<|im_start|>user\n请问长江是一条什么样的河<|im_end|>\n<|im_start|>assistant\n河流<|im_end|>\n',
]

raw = open(HERE + 'digit16.txt', encoding='utf-8').read()
items = ['<|im_start|>user' + p for p in raw.split('<|im_start|>user') if p.strip()]
assert len(items) == 100

# ---- A ----
out = []
for i, it in enumerate(items):
    out.append(it)
    out.append(FILL[i % 3])
out.append(FILL[1])
open(HERE + 'digit16_fill.txt', 'w', encoding='utf-8', newline='\n').write(''.join(out))

# ---- B ----
rng = random.Random(20261214)
pool = [chr(c) for c in range(0x4E00, 0x9FA0)]            # CJK unified ideographs
rng.shuffle(pool)
# keep only chars the tokenizer emits as a single token with an id: checked afterwards by count
words = ['%s%s' % (pool[2 * i], pool[2 * i + 1]) for i in range(100)]
assert len(set(words)) == 100
outb = []
for it, w in zip(items, words):
    outb.append(re.sub(r'题\d\d', w, it, count=1))
open(HERE + 'digit16_apart.txt', 'w', encoding='utf-8', newline='\n').write(''.join(outb))
print('fill records:', len(out), ' apart records:', len(outb))
print('apart key sample:', [re.search(r'user\n(.*?)<\|im_end\|>', x).group(1) for x in outb[:6]])
