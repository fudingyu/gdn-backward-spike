# -*- coding: utf-8 -*-
"""Fold the 12-13 review corrections into the generator itself (so regeneration keeps them).

The document is generated; editing it by hand is undone by the next run.  These four replacements
touch only the conclusions that the review superseded, plus the §3 bullet that is now resolved.
Byte-level, LF-only source asserted.
"""
P = 'night1210/make_results_1213.py'
t = open(P, 'rb').read().decode('utf-8')
assert '\r\n' not in t

REP = [
    # 3. capacity curve: exposure arithmetic
    ('学到的条数 6 / 9 / 1，n=100 那格同时受曝光少（64 ep）影响。',
     '学到的条数 6 / 9 / 1，n=100 那格同时受曝光少（64 ep）影响。'
     '按“干净开头出现次数”折算，曝光约为 n=20 136 次、n=50 90 次、n=100 62 次（1 : 0.66 : 0.46），'
     '远缓于 exact 的 1 : 0.6 : 0.03 ⇒ 曝光不能单独解释 n=100 的塌陷（12-13 复核补充）。'),
    # 7. rank: no sampling noise exists
    ('无单调趋势，6 vs 7 在 n=20 的二项噪声内（sd≈2.1）⇒ 与"秩=速度旋钮"一致。',
     '无单调趋势 ⇒ 与“秩=速度旋钮”一致。'
     '复核修正：训练是确定性的、没有抽样噪声，6/2/7 是三种秩各自的确定性结果；'
     '单种子下无法与三次初始化各自的吸引域区分，要给误差棒得改 `llama-adapter.cpp:649` 的初始化常数（§6.2）。'),
    # 8. identity: reproducible per recipe, changes with ordering
    ('所以"预算 6–9 条"不能读成"固定记住某 6 条"，run 间身份会换，只有条数大致稳定（6/6/2/7）。',
     '所以“预算 6–9 条”不能读成“固定记住某 6 条”。'
     '复核修正：同配方重跑身份**逐位复现**（训练确定性，§6.2）；换排布才换身份，'
     '而且既不是“题目好记”也不是“位置 0 特权”（§6.3）——最站得住的写法是'
     '“少数条目槽位（5–7 条，n=50 时 9 条）+ 不占槽位的规则能力”。'),
    # 3 (open items): reproducibility is settled
    ("'- **重复性**：同一 n=20 配方重训（`n20rep_160ep`，另一 Agent 于 12-13 中午启动）用来判定 6/20 是否复现；'\n"
     "      '结合上表第 8 条，预期\"条数可能复现、身份不复现\"。'",
     "'- **重复性：已结案（12-13 复核）**——同配方重训 `n20rep_160ep` 的答对集合与 20 条贪心输出'\n"
     "      '逐条相同，训练本身是确定性的（§6.2）；身份是否复现取决于是否换排布/配方（§6.3）。'"),
]
for old, new in REP:
    n = t.count(old)
    assert n == 1, 'anchor count %d for %r' % (n, old[:40])
    t = t.replace(old, new)
open(P, 'wb').write(t.encode('utf-8'))
print('4 corrections folded into the generator')
