# -*- coding: utf-8 -*-
"""Patch make_results_1213.py (12-13 review).

1) add the two permutation runs to RUNS
2) the generated sentence about "身份每次不同" is wrong now: training is deterministic
3) append the hand-written review section from night1210/review_sec6.md, so regenerating the
   document never loses it

Byte-level edit, LF-only file asserted.
"""
import re

P = 'night1210/make_results_1213.py'
b = open(P, 'rb').read()
assert b.count(b'\r\n') == 0, 'file is not LF-only'
t = b.decode('utf-8')

# 1) RUNS
old = "    ('n20rep_160ep',                'tail 2e-5→2e-6/16ep，20 条，160 ep（重训复现）', '12-13 复现检验'),\n]"
new = ("    ('n20rep_160ep',                'tail 2e-5→2e-6/16ep，20 条，160 ep（重训复现）', '12-13 复现检验'),\n"
       "    ('n20rot12_160ep',              '同上但语料轮转 12 位（item 12 到位置 0）',        '12-13 换排布'),\n"
       "    ('n20disp_160ep',               '同上但语料打散排布（item 0–3 分散）',            '12-13 换排布'),\n]")
assert t.count(old) == 1, 'RUNS anchor %d' % t.count(old)
t = t.replace(old, new)

# 2) the generated conclusion line
old2 = "        A('⇒ 条数大致稳定、**身份每次不同**；\"预算 6–9 条\"只能当数量级，不能当固定集合。')"
new2 = ("        A('⇒ 条数稳定（rank 8 的四种排布 6/6/6/5）、**身份随排布与配方而变**；'\n"
        "          '同配方重跑逐位复现（训练确定性，见 §6.2）。')")
assert t.count(old2) == 1, 'sentence anchor %d' % t.count(old2)
t = t.replace(old2, new2)

# 3) carry the hand-written review section
old3 = """    with open(OUT, 'w', encoding='utf-8', newline='\\n') as f:
        f.write(chr(10).join(L))"""
new3 = """    # section 6 is written by hand (night1210/review_sec6.md): append it so regeneration
    # never loses the review
    sec6 = os.path.join(HERE, 'review_sec6.md')
    tail = ''
    if os.path.exists(sec6):
        tail = chr(10) + open(sec6, encoding='utf-8').read().rstrip(chr(10)) + chr(10)
    with open(OUT, 'w', encoding='utf-8', newline='\\n') as f:
        f.write(chr(10).join(L).rstrip(chr(10)) + chr(10) + tail)"""
assert t.count(old3) == 1, 'write-block anchor %d' % t.count(old3)
t = t.replace(old3, new3)

open(P, 'wb').write(t.encode('utf-8'))
print('patched:', len(t.encode('utf-8')), 'bytes')
