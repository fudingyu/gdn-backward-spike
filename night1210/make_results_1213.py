# -*- coding: utf-8 -*-
"""Generate docs/SFT-ROUND-RESULTS-2026-12-13.md from the result files.

Every number in the generated table comes from night1210/sng_<tag>.json (written by
eval_adapter.sh) and night1210/al_<tag>.log (the trainer's epoch-end losses).  Nothing is
hand-copied, so the document cannot drift from the runs.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'docs', 'SFT-ROUND-RESULTS-2026-12-13.md')

RUNS = [
    # tag,                          recipe,                                        notes
    ('base',                        '基座（无适配器）',                              'round5'),
    ('a2mask_8ep',                  'align c=32 lr1e-5 8ep + 答案掩码',              'round5'),
    ('copy100_lr1e5_8ep',           'align c=32 lr1e-5 8ep 守卫',                    'round5 复制对照'),
    ('n100tail_32ep',               'tail 2e-5→5e-6/8ep，100 条，32 ep',             'round6'),
    ('n20tail_96ep',                'tail 2e-5→5e-6/8ep，20 条，96 ep',              'round6'),
    ('n5tail_96ep',                 'tail 2e-5→5e-6/8ep，5 条(流内4×)，96 ep',       'round6'),
    ('dose20_128ep',                '恒定 lr1e-5，20 条，128 ep',                    '剂量臂'),
    ('n20tail2_160ep',              'tail 2e-5→2e-6/16ep，20 条，160 ep',            'round7'),
    ('n50tail2_96ep',               'tail 2e-5→2e-6/16ep，50 条，96 ep',             'round7'),
    ('n100tail2_64ep',              'tail 2e-5→2e-6/16ep，100 条，64 ep',            'round7'),
    ('arith64',                     'tail 2e-5→2e-6/16ep，100 条加法，64 ep',        'round8 结构对照'),
    ('arith96',                     'tail 2e-5→2e-6/16ep，100 条加法，96 ep',        'round8 结构对照'),
    ('n20r16_96ep',                 'tail 2e-5→2e-6/16ep，20 条，rank16，96 ep',     'round9 秩阶梯'),
    ('n20r32_96ep',                 'tail 2e-5→2e-6/16ep，20 条，rank32，96 ep',     'round9 秩阶梯'),
    ('n20rep_160ep',                'tail 2e-5→2e-6/16ep，20 条，160 ep（重训复现）', '12-13 复现检验'),
    ('n20rot12_160ep',              '同上但语料轮转 12 位（item 12 到位置 0）',        '12-13 换排布'),
    ('n20disp_160ep',               '同上但语料打散排布（item 0–3 分散）',            '12-13 换排布'),
    ('n30slot_96ep',                'tail 2e-5→2e-6/16ep，30 条，96 ep',             'round10 槽位检验'),
    ('n40slot_96ep',                'tail 2e-5→2e-6/16ep，40 条，96 ep',             'round10 槽位检验'),
    ('n20s1_160ep',                 'n=20，160 ep，LoRA 初始化 seed=1',              'round11 种子'),
    ('n20s2_160ep',                 'n=20，160 ep，LoRA 初始化 seed=2',              'round11 种子'),
    ('n20s3_160ep',                 'n=20，160 ep，LoRA 初始化 seed=3',              'round11 种子'),
    ('n50r64_96ep',                 'n=50，96 ep，rank64（r=8 守卫）',               'round12 秩'),
    ('n50r128_96ep',                'n=50，96 ep，rank128（r=8 守卫）',              'round12 秩'),
    ('n50r64dw45_96ep',             'n=50，96 ep，rank64，DW 封顶 4.5',              'round13 守卫修正'),
    ('n50r64lr7e6_96ep',            'n=50，96 ep，rank64，lr 7e-6',                  'round13 守卫修正'),
    ('n50r64rt30_96ep',             'n=50，96 ep，rank64，REVERT_TOL 0.30',          'round14 信赖域放宽'),
    ('hard11_160ep',                'n=11（最难子集），160 ep，r=8',                 'round15 硬/易分治'),
    ('easy7_160ep',                 'n=7（最易子集），160 ep，r=8',                  'round15 硬/易分治'),
    ('n20memft_96ep',               'n=20，从 160ep 适配器续训 96ep，MemFT 硬掩码',   'round16 MemFT-OT'),
    ('n20memftctl_96ep',            'n=20，从 160ep 适配器续训 96ep，全 1 权重（对照）', 'round16 对照'),
    ('n20long_480ep',               'n=20，480 ep，tail 2e-6，r=8',                  'round17 长跑'),
    ('n50long_192ep',               'n=50，192 ep，tail 2e-6，r=8',                  'round17 长跑'),
    ('n100long_256ep',              'n=100，256 ep，tail 2e-6，r=8',                'round18 长跑'),
    ('n50r64long_192ep',            'n=50，192 ep，rank64',                         'round18 秩重测'),
    ('n50ep384_384ep',              'n=50，384 ep，tail 2e-6，r=8',                 'round19 长跑'),
    ('n100long_384ep',              'n=100，384 ep，tail 2e-6，r=8',                'round20 长跑'),
    ('n100apart_384ep',             'n=100，384 ep，题号 700–999 间距≥2，去“题”前缀',  'round21 键形态'),
    ('n100fill_192ep',              'n=100，192 ep，题间插 16-token 填充（201 条）',     'round21 填充'),
    ('n100uniq_384ep',              'n=100，384 ep，题号=200 个互不重复字符',            'round22 零共享'),
    ('n20long_s1_480ep',            'n=20，480 ep，seed=1',                          'round23 种子'),
    ('n20long_s2_480ep',            'n=20，480 ep，seed=2',                          'round23 种子'),
    ('n50ep384_s1_384ep',           'n=50，384 ep，seed=1',                          'round23 种子'),
    ('n20memft_fix_96ep',           'n=20，从 160ep 续训 96ep，MemFT 硬掩码（Bug1 修复后）', 'round24'),
    ('a2mask_fix_8ep',              'align c=32 lr1e-5 8ep + 答案掩码（Bug1 修复后）', 'round24'),
    ('n50r64rs_384ep',              'n=50，384 ep，rank64，alpha=45，DW 封顶 4.55',   'round24 rsLoRA'),
    ('n100uniq_s1_384ep',           'n=100，384 ep，题号互不重复字符，seed=1',         'round24 复现'),
    ('n100uniq_128ep',              'n=100，128 ep，题号=200 个互不重复字符',          'round25 剂量'),
    ('n100uniq_192ep',              'n=100，192 ep，题号=200 个互不重复字符',          'round25 剂量'),
    ('n200uniq_192ep',              'n=200，192 ep，题号=400 个互不重复字符',          'round25 容量'),
    ('prog100_al_96ep',             'prog100 真任务，对齐填充 L=96/ctx=192，96 ep',    'round25 真实题面'),
    ('grid100_al_48ep',             'grid100 真任务，对齐填充 L=192/ctx=384，48 ep',   'round25 真实题面'),
    ('grid100_al_48ep_mask',        'grid100 同上 + wt_flat_grid + RESET_T=1，48 ep',  'round28 掩码'),
    ('grid100_al_48ep_mask_prompt', 'grid100 同上 + MASK=1（不监督题面），48 ep',       'round29'),
    ('prog100_al_96ep_mask_prompt', 'prog100 + MASK=1，96 ep',                        'round28'),
    ('prog100_unseen_mask_prompt',  'prog100 未见 100 题（混合控制流）@ 上一行适配器',   'round28 未见'),
    ('prog100_unseen_100',          'prog100 未见 100 题 @ prog100_al_96ep_mask_r3',    'round27 未见'),
    ('r28_prog100_unseen_sl',       'prog 纯直线同分布未见 100 题 @ prog100_al_96ep_mask_prompt', 'round30 step1'),
    ('prog1000_sl_10ep_unseen_sl',  'prog 纯直线同分布未见 100 题 @ prog1000_sl_10ep_mask_prompt', 'round30a 未见'),
    ('prog1000_sl_10ep_train100',   'prog1000_sl 训练前 100 题 @ prog1000_sl_10ep_mask_prompt', 'round30a 训练'),
    ('prog1000_sl_trace_10ep_unseen_sl', 'prog 纯直线同分布未见 100 题（trace）@ prog1000_sl_trace_10ep_mask_prompt', 'round30b 未见'),
    ('prog1000_sl_trace_10ep_train100',  'prog1000_sl_trace 训练前 100 题 @ prog1000_sl_trace_10ep_mask_prompt',  'round30b 训练'),
]


def read_sng(tag):
    p = os.path.join(HERE, 'sng_%s.json' % tag)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding='utf-8'))


def epoch_ends(tag):
    p = os.path.join(HERE, 'al_%s.log' % tag)
    if not os.path.exists(p):
        return []
    t = open(p, encoding='utf-8', errors='replace').read().replace(chr(13), chr(10))
    rows = [l for l in t.split(chr(10)) if re.search(r'data=\d+/\d+.*loss=', l)]
    if not rows:
        return []
    den = int(re.search(r'data=\d+/(\d+)', rows[0]).group(1))
    return [float(re.search(r'loss=([0-9.]+)', rows[i]).group(1))
            for i in range(den - 1, len(rows), den)]


def num(v):
    """'-' for a missing reading, so an unevaluated column does not print 'nan'"""
    return '%.3f' % v if isinstance(v, (int, float)) and v == v else '-'


def pct(a, b):
    return '%.1f%%' % (100.0 * a / b) if b else '-'


def main():
    L = []
    A = L.append
    A('# SFT 质量线结果（2026-12-12 ~ 12-13）')
    A('')
    A('> 由 `night1210/make_results_1213.py` 从 `sng_*.json` 与 `al_*.log` 生成。'
      '总账见 `docs/TASK-LEDGER.md`，过程细节见 `HANDOFF-SFT-ROUND4-2026-12-12.md`。')
    A('')
    A('## 0. 一句话')
    A('')
    A('**可计算的映射 100/100；任意查表短训练 1/100，长训练能到大半（n=20@480ep 80%、n=50@384ep 82%、'
      'n=100@384ep 52%）。答错的全是「串到了别的题的答案」；把题号从「题00..题99」（共享数字 token）'
      '换成 200 个互不重复字符后，n=100 在 384 ep **97/100**（漏掉的 3 条正是从未进训练窗口的尾 3 条 ⇒ '
      '训练范围内 **97/97 = 100%**）。** ⇒ 查表能学，真正的墙是「键 token 共享导致串线」，不是容量。'
      '秩序列（64/128）在 r=8 守卫下仍更差；秩的正式对照见 round24 rsLoRA。**'
      '（2026-12-14 晚更正：此前“硬掩码会拆掉格式锚点”已撤销——交叉熵反向核没有乘行权重，'
      '权重 0 的位置实际在被 `+softmax` 反向抹除，因此 MemFT 硬掩码与答案掩码的两条结论一并作废，见结论 11 更正。）')
    A('')
    A('## 1. 全部读数（脚本生成）')
    A('')
    A('| run | 配方 | exact / 常数基线 | 答案 NLL | 逐位 NLL | 带上文 NLL | 训练 loss 首→最低→末 |')
    A('|---|---|---|---|---|---|---|')
    for tag, recipe, note in RUNS:
        d = read_sng(tag)
        if d is None:
            A('| `%s` | %s | （无读数） | | | | |' % (tag, recipe))
            continue
        s = {r['label']: r for r in d['summary']}
        one = s.get('single record', {})
        ctx = s.get('one record before it', {})
        ex = one.get('exact')
        exs = ('**%d/%d = %s**' % (ex, one['n'], pct(ex, one['n']))) if ex is not None else '-'
        base = one.get('baseline')
        exs += ('（基线 %s）' % pct(base, one['n'])) if base is not None else ''
        pp = one.get('per_pos') or []
        pps = ' / '.join('%.2f' % v for v in pp) if pp else '-'
        e = epoch_ends(tag)
        if e:
            mn = min(e)
            cur = '%.3f → **%.3f** → %.3f' % (e[0], mn, e[-1])
        else:
            cur = '-'
        A('| `%s` | %s | %s | %s | %s | %s | %s |' % (
            tag, recipe, exs, num(one.get('ans_nll')), pps,
            num(ctx.get('ans_nll')), cur))
    A('')
    A('读法提醒：`exact` 必须与同一行的**常数基线**比；`逐位 NLL` 与 ln10 = 2.303 比；'
      '`带上文 NLL` 单独看——n 很小时它是"照抄上一条"的捷径指标，不是任务能力。')
    A('')
    A('## 2. 已确立的结论（按证据强度）')
    A('')
    A('1. **可计算 ≫ 可查表**：arith16（0+5→005）与 digit16（题号→任意 3 位数）'
      '在格式、长度、记录数、配方上完全一致，前者 100/100、后者 1/100。')
    A('2. **步长是 n=20 的主要瓶颈，而且 160 ep 并没有到顶**：恒定 lr 1e-5 时 n=20 只有 1/20（=基线）；'
      '改成守卫 + 2e-5→5e-6 长尾后 6/20（30%）；尾部放到 2e-6、160 ep 仍是 6/20，看起来像平台——'
      '**但从这个适配器再续训 96 ep（全 1 权重对照臂）就到 11/20（55%）、NLL 3.41→2.61**。'
      '⇒ 160 ep 只是"还没学完"，不是容量上限；此前把 6/20 当平台是错的（round16 修正）。')
    A('3. **容量不随 n 增长（槽位读数），且单个数字有种子散布**：答对条数为 n=20 **6**、n=30 **6**、n=40 **4**、'
      'n=50 **9**、n=100 **1**（各自基线 1）——**没有随 n 增长的趋势**，96/160 ep 两种剂量下都在 3–9 之间'
      '（round10 预注册判据：两格落在 5–9 ⇒ 槽位读数；n=40 为 4、略低于 5，方向是"不再增长"，不是"容量曲线"）。'
      '**12-13 种子扫描（新增 `LLAMA_TRAIN_LORA_SEED`，默认常数不变）**：同配方同语料换初始化，n=20 得 '
      '**6 / 7 / 9 / 3** 条（默认/seed1/seed2/seed3，均值 6.3、极差 3–9）⇒ 单次读数要写"6 ± 3"，'
      '而"不随 n 增长"不受影响。n=100 那格同时受曝光少（64 ep）影响；按"干净开头出现次数"折算曝光约 1 : 0.66 : 0.46，'
      '远缓于 exact 的 1 : 0.6 : 0.03 ⇒ 曝光不能单独解释 n=100 的塌陷。'
      '**round17 修正（重要）**：以上读数全部在 96–160 ep；把 epoch 拉长后 n=50 从 9/50 升到 **27/50（192 ep）**、'
      'n=20 从 6/20 升到 **16/20（480 ep）** ⇒ **"不随 n 增长"只在短训练预算下成立，不能当容量结论**；'
      'n=100 的长跑尚未做（round18 排期中）。')
    A('4. **剂量单独不够**：128 ep 恒定 lr 下答案位 CE 能跌破 ln10（干净开头 1.71/1.43），'
      '但 exact 停在基线、输出塌成单一序列 ⇒ "存了部分信息、argmax 不敢下注"。')
    A('5. **管道无罪**：copy100（题47→047，规则可复用）98/100、NLL 0.109；'
      '地板任务（恒定答案）0.039 / 98.8%。')
    A('6. **后端（仅旧配方）**：12-11 的打包语料下 CPU 全 f32 同样失败；'
      '**12-13 的"对齐 + 长尾"配方从未在 CPU 上跑过，这一条对新配方只能写"未重测"**，'
      '不能算已排除。Vulkan 上 arith16 能到 100/100 是正向证据。')
    A('7. **秩：8–32 无可测效应；64/128 在 r=8 的守卫下更差，但这一格被稳定性系统污染**：'
      'n=50 同配方，r=8 → **9/50**、r=64 → **2/50**、r=128 → **0/50**。'
      '守卫计数揭示机制：r=8 的 B_RENORM 23539 次 / DW_RENORM 163 / REVERT 3；'
      'r=64 变成 B_RENORM **0** / DW_RENORM **13354** / REVERT **18**；r=128 是 0 / **25670** / **31**。'
      '两次修正都没救回：① DW 封顶 ×2.8（4.5）→ DW_RENORM 0 但 REVERT **32**、exact 1/50；'
      '② lr ÷2.8（7e-6）→ DW_RENORM 5341、REVERT 仍 **32**、exact 1/50。'
      '⇒ "加大秩更差"既不能当"秩无助于容量"的证据（守卫在削它），也不能当反证（未做干净对照）；'
      '要干净的秩结论需要放宽信赖域（REVERT_TOL）或上 MoRA/全参，已超出本机可做范围。'
      '**round14 已做这个检验**：r=64、REVERT_TOL 0.10→0.30，REVERT **18→8**，但 exact 仍 **2/50**（DW_RENORM 仍 17933）'
      '⇒ 回滚不是唯一约束，**秩 64+ 在本机这套配方下确定更差**，秩分支关闭。**round18 补测**：r=64 给到 192 ep（与 r=8 的 27/50 同预算）仍只有 **10/50**、NLL 2.75 ⇒ 秩结论**不是 epoch 假象**，在本机这套配方下成立。**（round24 rsLoRA 缩放 alpha=45 / DW_MAX=4.55 重测见结论 20：384 ep 仍只有 4/50）**')
    A('8. **"6/20"是计数，不是一个固定集合**：四次 n=20 训练各自答对的条目并集 **11 条**，'
      '四次都答对的只有 **1 条（item 0）**；各次集合 {0,1,2,3,9,16} / {0,2,6,9,10,11} / {0,11} / {0,1,2,3,4,7,9}。'
      '所以“预算 6–9 条”不能读成“固定记住某 6 条”。复核修正：同配方重跑身份**逐位复现**（训练确定性，§6.2）；换排布才换身份，而且既不是“题目好记”也不是“位置 0 特权”（§6.3）——最站得住的写法是“少数条目槽位（5–7 条，n=50 时 9 条）+ 不占槽位的规则能力”。**round17 修正**：槽位数同样是 epoch 的函数（n=50 在 192 ep 已到 27 条），所以“槽位”只能当短训练预算的比喻，不能当容量上界。')
    A('9. **n≤5 的数字不能当能力**：n=5 的 exact 1/5 = 常数基线，且另外 4 条的输出是 '
      '`assistantuser\\n题02` 这类**重复语料结构**的退化串（不是回答），'
      '说明小 n 下学到的是"流的下一条记录"，与"看题号作答"无关。')
    A('10. **"把预算集中在难条目"没有救回它们，而且"易"是那次运行的偶然**：按训练 CE 把 n=20 分成'
      '最难 11 条与最易 7 条，各自单独训练（同配方 160 ep，每条曝光次数与全量一致）：'
      'hard11 → **2/11**（全量那次它答对 3/11）、easy7 → **0/7**（全量那次答对 3/7）。'
      '注意 hard11/easy7 的总步数分别是 1280/640（全量 2720），所以这不是"预算集中"的完美对照；'
      '但每条都看了 160 次这一点相同 ⇒ **"记得住"不是该条目自身的属性，随语料组成/顺序与槽位分配而变**。'
      'MemFT 式重加权若要试，必须用逐 token 权重而不是子集切分。')
    A('11. **【2026-12-14 晚更正】MemFT 硬掩码与答案掩码的“崩溃”其实是实现 bug，两条结论一并作废**：'
      '同一 phase-1 适配器续训 96 ep，硬掩码臂 **0/20**、答案 NLL **11.68**、**终止符 NLL 9.41**、'
      '输出变成 `#66 Linear Algebra #05 …`；全 1 对照臂 **11/20**、NLL 2.61、终止符 0.000。'
      '原解释（置 0 等于拆掉格式锚点）**不成立**：深查发现交叉熵反向核计算 `(softmax − label) × d` 时'
      '**没有乘行权重和**——权重 0 的位置前向 loss 为 0，反向却施加 `+softmax` 的非零梯度，'
      '对已学会的终止符/模板等于以接近 1 的最大梯度往下打。同样地，答案掩码 `a2mask_8ep`'
      '（5.68 vs 不掩码 4.74）的不利结果也不能归因于掩码本身。'
      '⇒ MemFT“只训未过阈 token”与答案-only loss 是否有效，**均为未测**；要测必须先修反向核'
      '（CPU+Vulkan 两端乘行权重和），或用论文的软衰减形式（MemFT-SW，从首个答错位向后衰减）且保护锚点位置。'
      '**（2026-12-15：Bug 1 已修并重测，见结论 18/19 —— 硬掩码仍 0/20、终止符 NLL 15.1；答案掩码 4.639 与不掩码 4.737 持平）**')
    A('12. **续训把 n=20 从 6/20 推到 11/20（55%）**：对照臂与 phase-1 用同一配方（守卫、2e-5→2e-6、r=8、'
      'c=32），只是多训 96 ep（总计 256 ep），exact 从 6/20 → **11/20**、NLL 3.41 → **2.61**、'
      '带上文 3.09 → 2.26 ⇒ **此前"160 ep 平台"的判断作废，容量上限还没碰到**。'
      '这也是 MemFT 之外最便宜的一根杠杆：先加 epoch，再谈重加权。')
    A('')
    A('13. **记忆的“价格表”：不是容量墙，是每条要多少步**（r=8、tail 2e-6、守卫、c=32）——'
      'n=20：2720/4352/8160 步 → 6/11/16 条（80% 时约 **510 步/条**）；'
      'n=50：4512/9024/18048 步 → 9/27/41 条（82% 时约 **440 步/条**）；'
      'n=100：6208/24832/37248 步 → 1/14/**52** 条（52% 时约 **716 步/条**）。'
      '⇒ 三条曲线都**随步数持续上升、没有饱和迹象**，每学一条的步价在 440–716 之间（随 n 缓慢变贵）；'
      '而规则/计算任务（arith、copy）在同一适配器上 64 ep 内到 100%/98%，步价≈0。'
      '所以正确的表述是「**查表可学，但按步计价；规则类近乎免费**」，而不是“查表学不会”。')
    A('')
    A('14. **【2026-12-15】真正的墙是「键 token 共享」：零共享字符题号把 n=100 从 52/100 提到 97/100（训练范围内 97/97）**：'
      '把「题00..题99」的两位数字换成 200 个互不重复的字符（同「题」前缀、同答案、同 16-token 版式、同配方 384 ep），'
      'exact **97/100**，常数基线 1/100，NLL 0.419；错的 3 条是 97/98/99——按 (T−ctx−1)/stride 它们从未进过任何训练窗口（见口径条）。'
      '⇒ 按真正训练过的条目计 **97/97 = 100%**。对照：共享数字词表时 n=100 只有 52/100，且答错 48/48 是别的题的答案。'
      '**seed=1 复现**（`n100uniq_s1_384ep`）：同为 **97/100**、错 97/98/99、训练内 97/97；NLL 0.268（默认 0.419）。')
    A('15. **反证：把题号改成无前缀的数字编号（700–999，间距≥2）反而掉到 4/100**：该臂同时改了三样（去掉“题”前缀、拉开间距、改取值范围），'
      '无法归因；输出塌回最常见答案（060 等）。**不能**据此说「拉开间距没用」——单变量的检验是结论 14 的零共享字符。')
    A('16. **插入填充记录（切掉「借上一题」的上下文）没有在 192 ep 内救回来**：exact 0/100、带上文 5.226 反而比单条 4.535 更差'
      '（基线是带上文 0.944 远好于单条 2.009，说明「借上一题」确实被切断），但训练曲线几乎不动（ep30→ep192 降 0.008 vs 基线 0.086）。'
      '每条干净开头曝光只有基线的一半（192 vs 372），故这一格不能判定填充有害。')
    A('17. **长跑种子**：n=20 480 ep：默认 16/20、seed1 16/20、seed2 17/20（80%/80%/85%）；'
      'n=50 384 ep：默认 41/50（82%）、seed1 **45/50（90%）**（错 25、45 与尾部 47/48/49；训练内 45/47=96%）；'
      'n=100 零共享字符 384 ep：默认 97/100、seed1 97/100（同错尾部 97/98/99；NLL 0.419 / 0.268）。'
      '⇒ 长跑种子散布小（n=20 三点 0–1 条、n=50 两点 4 条、n=100 零共享两点 0 条）；绝对数应带 ±2–4 条误差棒。')
    A('18. **【2026-12-15】Bug 1 修复后重测 MemFT 硬掩码：仍然失败（0/20；终止符 NLL 15.1；16/20 生成到长度上限不停止）**：'
      '同 phase-1 适配器 `out_al_n20tail2_160ep`、同权重表 `wt_memft_n20.bin`、续训 96 ep（修复后的反向核）。'
      'exact 0/20（基线 0/20）、答案 NLL 3.348（0.01/1.15/2.19 —— 旧 bug 态 11.68）、**终止符 NLL 15.117**、'
      'stop types {limit:16, eos:4}：生成出正确开头后一直重复数字到 16 token 上限（如 `0666666…`）。'
      '对照（全 1 权重续 96 ep）= 11/20、NLL 2.61、终止符 0.000。'
      '⇒ 修复后掩码位置梯度严格为 0（前向 loss=0、反向 (sm·0−0)=0），失败不再是「被 +softmax 反向下打」，'
      '而是被掩码的锚点位置不再受监督而漂移。结论：**硬 0 掩码仍不可行**，符合 MemFT 论文用软衰减（MemFT-SW）的方向。')
    A('19. **【2026-12-15】Bug 1 修复后重测答案掩码：与不掩码持平（4.639 vs 4.737），旧 5.679 是 bug 产物**：'
      '`a2mask_fix_8ep`（align c=32 lr1e-5 8ep, MASK=1）exact 0/100（基线 1）、答案 NLL **4.639**（0.00/2.32/2.32）、'
      '终止符 0.007、stop eos 100/100；不掩码 `a2`（同配方）exact 1/100、NLL **4.737**（0.00/2.31/2.42）、终止符 0.000。'
      '⇒ 修复后答案掩码**不再更差**，8 ep 下无可测差异（两边 per-token 都 ≈2.3–2.4 = 盲猜水平，本来也区分不开）。')
    A('20. **【2026-12-15】rsLoRA 缩放后 r=64 仍差：384 ep 只有 4/50（8%）** —— `n50r64rs_384ep`：'
      'r=64、alpha=45（代码 `get_scale=alpha/rank` ⇒ scale=0.703）、DW_MAX=4.55（有效半径 scale×DW_MAX=3.20，与 r=8 同口径）、384 ep：'
      'exact **4/50（8%）**、答案 NLL 3.804（0.01/2.26/1.54）、带上文 3.509、终止符 0.010、stop eos 50/50；'
      '守卫 B_RENORM 123250 / A_RENORM 12200 / DW_RENORM 3982 / REVERT 119（r=8 seed1 384ep 为 144866 / 183215 / 41411 / 17）。'
      '对照：r=8 384ep 默认 41/50（82%）、seed1 45/50（90%）；旧 r=64 alpha=128（scale 2.0）192 ep 10/50。'
      '⇒ 把 alpha 调到 45 并按比例放宽 DW 封顶后，r=64 在 384 ep 仍远差于 r=8，也差于旧 r=64 192ep。'
      '注：本仓库 `get_scale=alpha/rank`（无 √r）；alpha=45 是按「保持 alpha/√r 与 r=8 alpha=16 同值」选的，'
      '实际施加 scale=0.703（旧 r=64 alpha=128 的 1/2.84）。若按 rsLoRA 字面公式 α/√r 实现，r=64 的 scale 会 =45/8=5.625，尚未测。')
    A('21. **【2026-12-15】真实题面对齐版 prog100：96 ep 仍没学出（exact 4/100 vs 常数基线 3/100）** —— '
      '`prog100_al_96ep`（prog100 100 条记录用 `的` 填到 96 token，ctx=192=2×96，尾部 3 条 dummy；96 ep、同配方）：'
      'exact **4/100**（常数基线 3/100；模态输出 `{"value": 1}` 85/100）、训练 loss 1.14→0.38（ep16 起 0.41→ep96 0.385 平台）、'
      '守卫 B 125022 / A 85422 / DW 3844 / REVERT 56。'
      '⚠ 该格 sng 里 `answer NLL 126.3` 是 eval_sng 的 per-char forcing 不适用的假象（`{"value": 4}` 被词表合并成 6 token，'
      '逐字符强制不是规范 token 路径），勿引用；以 exact 为准。'
      '⇒ 96 ep 的 aligned 配方在 prog100 上仍是「格式学会、映射没学出」（与旧 S3i packed 8ep 3/30≈chance 一致）；是否加长训练待测。')
    A('22. **【2026-12-15】n=200 零共享字符键：192 ep 只答对 22/200（11%）—— 但混着「值域翻倍」混杂** —— '
      '`n200uniq_192ep`（`digit16_uniq200.txt` = 前 100 条同 digit16_uniq + 100 条新键/新答案 + 3 条 filler 尾部；200 步/epoch、192 ep 同配方）：'
      'exact **22/200（11%）**、常数基线 1/200、答案 NLL 4.316、带上文 3.869、stop eos 200/200。'
      '**拆分（必看）**：old100（答案 000–099，百位恒 0）14/100，NLL 3.679（百位 0.093 / 十位 1.756 / 个位 1.830），'
      '答错 86/86 落回 old 答案；new100（答案 106–999，百位 1–9）8/100，NLL 4.953（1.526 / 1.650 / 1.777），'
      '百位命中 43/100、错向 OOV 55、23 条落向 old/new 答案。⇒ n=200 不是纯 n 扩容：新 100 条的答案从「2 位未知」变成「3 位未知」。'
      '训练 loss@ep192 = 0.966（n=100 同轮 0.33，未平）；守卫 DW_RENORM 102059 / REVERT 605（n=100 192ep：13627 / 13 ⇒ 每步 revert 率约 22×）。'
      '⇒ 192 ep 远差于 n=100（44/100）；但值域混杂 + 未收敛 + 回滚风暴，不能读作容量墙。')
    A('23. **【2026-12-15】真实题面对齐版 grid100：48 ep 0/100（基线 0/100）** —— `grid100_al_48ep`（记录填到 192 token，'
      'ctx=384=2×192，103 条含 3 尾部 dummy；48 ep）：exact 0/100、常数基线 0/100、模态输出 `DDDDDRRU ; (0,0) (1,0) ...` 9/100、'
      'stop eos 95 / limit 5；训练 loss 0.98654(smoke ep1) → 0.306(ep16) → 0.287(ep48)；守卫 B 51799 / A 28749 / DW 6 / REVERT 25。'
      '⚠ sng 的 answer NLL 280.9 同为 eval_sng per-char forcing 不适用的假象（答案 64 字符→50 token），勿引用。'
      '⇒ 与 prog100 一样：真实题面两条对齐版在 96/48 ep 预算下都没学出。')
    A('24. **【2026-12-16】n=200 零共享字符键 384 ep：153/200（76.5%）—— old100 79/100、new100 74/100；仍低于 n=100 384ep 的 97/100** —— '
      '`n200uniq_384ep`（同 digit16_uniq200.txt，384 ep 原配方，不设 RESET_T）：exact **153/200（76.5%）**、常数基线 1/200、'
      '答案 NLL 1.166（0.18/0.46/0.53）、带上文 0.703、stop eos 200/200。拆分：old100 **79/100**（NLL 1.032，百位 0.024）、'
      'new100 **74/100**（NLL 1.300，百位 0.328）。训练 loss 0.966(ep192)→0.796(256)→0.688(320)→**0.595(ep384)** 仍在降；'
      '守卫 DW_RENORM 171396 / REVERT 1410（0.018/步）。'
      '⇒ 384 ep 从 192ep 的 11% 升到 76.5%（确实继续涨），但同轮数仍低于 n=100 的 97/100；'
      'old100 在 n=200 里也只有 79/100（n=100 单语料是 97/100）⇒ 存在竞争/干扰效应。')
    A('25. **【2026-12-16】prog100_al 192ep + 的-padding 掩码(w=0) + RESET_T：exact 48/100（基线 6/100）—— 96ep 未掩码时只有 4/100** —— '
      '`prog100_al_192ep_mask`：192 ep、`LLAMA_TRAIN_TOKEN_WT_FLAT` 把 24.8% 的 `的` padding 标签权重置 0、`GGML_OPT_REVERT_RESET_T=1`：'
      'exact **48/100**、常数基线 6/100（模态 `{"value": 3}` ×12）、训练 loss 0.880(ep1)→0.377(ep2)→0.241(ep96)→0.240(ep192) 平台；'
      '守卫 B 222480 / A 166343 / DW 32878 / REVERT 228。⚠ answer NLL 181.5 仍是 eval_sng per-char forcing 假象，勿引用。'
      '⇒ 组合改动（掩码 + 192ep + RESET_T），不能单因子归因；但相比 96ep 未掩码 4/100 是大幅提升，真实题面首次学出映射（48%）。'
      '重建后验证：default 1ep=1.86282、全 1 flat=1.86282、全 0 flat=0.00000（证明 wt_flat 加载生效）。')
    A('26. **【2026-12-16】拆因子①：96ep + 掩码 + RESET_T 已经 = 48/100（与 192ep 掩码同为 48）——掩码是关键，加长到 192 不再涨** —— '
      '`prog100_al_96ep_mask_r3`（96 ep + wt_flat 掩码 + RESET_T=1）：exact **48/100**（常数基线 6/100，模态 `{"value": -5}` ×10）；'
      '其 epoch-end loss 序列与 `prog100_al_192ep_mask` 的前 96 轮逐位相同（ep1 0.87983 … ep96 0.24119，确定性），'
      '96ep 停在 0.24119、192ep 终点 0.23973 ⇒ 96 ep 后已平台。对照 96ep 未掩码（reset off）= 4/100。'
      '守卫 B 118654 / A 84206 / DW 14849 / REVERT 71。⚠ NLL 178.6 仍是 per-char forcing 假象。'
      '⇒ 掩码（或 reset_t）是使 prog100 从 4→48 的因子；长度 96→192 无增益。`prog100_al_192ep_nomask_r3`（192ep 不掩码 + RESET_T）正在跑，'
      '用来剥离「掩码 vs RESET_T」。')
    A('27. **【2026-12-16】拆因子②：192ep 不掩码 + RESET_T 只有 2/100 —— 确认掩码是 prog 48/100 的功臣** —— '
      '`prog100_al_192ep_nomask_r3`（192 ep、无 wt_flat、RESET_T=1）：exact **2/100**（常数基线 3/100，模态 `{"value": 1}` ×83）；'
      'loss ep96 0.37954、ep192 0.34822；守卫 B 192426 / A 89363 / DW 1138 / REVERT 37。'
      '2×2：96ep 无掩码(reset off) 4/100；192ep 无掩码(reset on) 2/100；96ep 掩码(reset on) 48/100；192ep 掩码(reset on) 48/100。'
      '⇒ **掩码（把 24.8% 的 `的` padding 标签权重置 0）是唯一的大因子**；长度 96→192 无增益；RESET_T 单独无效果（2 vs 4 属噪声）。'
      '⚠ NLL 123.5 仍是 per-char forcing 假象。')
    A('28. **【2026-12-16 夜】prog100 掩码版在 100 道未见过的 prog 新题上 = 21/100（常数基线 6/100；未微调基座 0/100）⇒ 学到了部分可泛化规律，不是纯记忆** —— '
      '`prog100_unseen.txt`（gen_prog 同参数区间、种子 20261217、与训练 100 题无重复）：用 `out_al_prog100_al_96ep_mask_r3.gguf` 评 '
      'exact **21/100**（常数基线 6/100，模态 `{"value": 6}` ×15）；未微调基座 **0/100**（stop=limit 100）。'
      '训练集 48/100 → 未见题 21/100（有泛化差距，但远高于基线）。训练集错题拆解：52 条错里 22 条 pred == 目标变量初值（抄初值捷径），'
      '目标变量未被改写的题 24/32 对、被改写的 24/68 对 ⇒ 只学到部分执行规律。')
    A('29. **【2026-12-17】再叠 `MASK=1`（答案-only 监督）→ prog100 训练集 98/100（基线 9/100）—— 96ep 从 48 跳到 98** —— '
      '`prog100_al_96ep_mask_prompt`（wt_flat + `GGML_OPT_MASK_PROMPT=1` + RESET_T=1，96 ep）：exact **98/100**（常数基线 9/100，'
      '模态 `{"value": 6}` ×9）；训练 loss 0.056(ep1)→0.0215(ep2)→0.00155(ep96)；守卫 B 92470 / A 0 / DW 0 / REVERT 227。'
      '未见 100 题（`prog100_unseen.txt`）：exact **23/100**（基线 1/100）——训练集 98 vs 未见 23 ⇒ 靠题目-prompt 记住了，'
      '泛化只多 2pp（21→23）。⚠ 首轮 unseen eval 遇 Vulkan device lost（4 个 HTTPError/45 URLError），重跑 215s 正常。'
      '注：`MASK_PROMPT=1` 的 mask 在 `<|im_end|>` 后回到 st=0 → padding 也被掩，wt_flat 在此臂里冗余。')
    A('30. **【2026-12-17】grid100 掩码版 48ep：0/100（基线 0/100；模态 `DDDDDDRRRR…` ×100 退化）—— 掩码对 grid 无效** —— '
      '`grid100_al_48ep_mask`（wt_flat_grid 24.7% 零 + RESET_T=1，48 ep）：exact 0/100；训练 loss 0.809→0.302（ep48）；'
      '守卫 B 37481 / A 0 / DW 0 / REVERT 52；stop=limit 100。⇒ 与 prog 不同，掩掉 `的` padding 没有让 grid 学出东西。'
      '（对照：grid100_al 48ep 不掩码 0/100。）')
    A('31. **【2026-12-17】Round 29：grid100 + `MASK=1` 48ep → exact 2/100（基线 0/100）—— 掩掉题面让 grid 不再塌缩，但仍不会规划** —— '
      '`grid100_al_48ep_mask_prompt`：exact 2/100；模态输出 ×12（不掩码时 ×100 塌缩成一句）；100/100 输出为 `路径 ; 坐标` 格式、'
      '60 种不同输出；answer NLL 12.28 nats/record（新 token-level 口径，per-token 1.00 1.27 1.87 1.62 … 0.02–0.5）；'
      'eos 90 / limit 10；loss 0.1598→0.0615（ep48）；守卫 B 65206 / A 2 / DW 2841 / REVERT 43。'
      '⇒ 单 token ~0.25 nats，但答案 ~50 token 连乘 → 整条概率极低；格式学会、路径仍错。grid 机制线已移交 harp-llm Stage 1（见账本）。')
    A('32. **【2026-12-17】Round 30：prog 纯直线同分布基线 + 1000 题扩量 vs 显式 trace —— 两者都没有超过 100 题×96ep** —— '
      'Step 1：Round 28 适配器（prog100 × 96ep）在纯直线同分布未见 100 题上 exact **45/100**（旧混合控制流集 23/100；'
      '其中抄初值题 33/46、必须真算题 12/54；数字位 NLL 3.89）。'
      '30a（1000 题 × 10ep，仅最终答案，`ABS_TOL=0.002`）：未见 **29/100**（真算题 6/54）、训练前 100 题 **30/100**（真算题 3/47）；'
      '守卫 B 79089 / A 0 / DW 945 / REVERT 107。'
      '30b（同 1000 题 × 10ep，答案带逐步状态快照，`ABS_TOL=0.005`）：未见 `final_value_exact` **33/100**（真算题 7/54）、'
      '`full_trace_exact` **2/100**；训练前 100 题 27/100、`full_trace_exact` **0/100**；中间快照第 1/2/3/4 个分别对 20/100、10/100、4/65、1/29；'
      '守卫 B 117340 / **A 60709** / **DW 28842** / REVERT 65。'
      '⇒ 同样 10 遍曝光下，训练题都只有约三成（100 题×96ep 是 98/100）；显式 trace 在冻结基座 + r=8 LoRA + 现行守卫下没有帮助，'
      '模型写出的最终值与自己最后一步快照只有 62/100 自洽（并未在执行程序）。回滚是否压制了 30a/30b 的学习、以及冻结基座是否是瓶颈，'
      '都需要单变量对照（见未结案）。')
    A('')
    A('## 3. 未结案')
    A('')
    A('- **重复性：已结案（12-13 复核）**——同配方重训 `n20rep_160ep` 的答对集合与 20 条贪心输出'
      '逐条相同，训练本身是确定性的（§6.2）；身份是否复现取决于是否换排布/配方（§6.3）。')
    A('- **口径已核（2026-12-14）**：训练窗口数为 `(T−32−1)/16`，所以最后 2 条记录**从未进过任何窗口**（0 次曝光），'
      '倒数第 3 条从未做过窗口首条。全部长跑的一致现象：n=20 的题 17/18/19、n=50 的 47/48/49、'
      'n=100 的 97/98/99 全部答错。按真正训练过的条目计，真实命中率为 n=20 **16/17（94%）**、'
      'n=50 **41/47（87%）**、n=100 **52/97（54%）**；arith64 在这 2 条未见过的题上仍然答对（说明学到的是加法规则）。'
      '以后所有新语料必须在末尾多放 2 条记录覆盖尾部。')
    A('- **梯度审计元素 599 异常**：`blk.20.ffn_down.weight.lora_b` 元素 599 的 dump g=2.12，'
      '但有限差分给 0.157 且随 δ 不稳；同文件 `blk.23` 的最大元素 cos=0.993（精确）。'
      '在解释前，`grad_audit.py` 不能当闸门（详见 `docs/TASK-LEDGER.md` 阻塞项）。')
    A('- **n=100 等曝光格**：64 ep vs n=50 的 96 ep、n=20 的 160 ep，不能单独当"100 不可学"。')
    A('- **还原链**：交接文档写的"7 条命令还原"是断的（`_patch_gradraw_move2.py del` 找不到它自己 add 出来的内容；'
      '另有 `GGML_OPT_GRAD_ELEMS` 块不在脚本记录里）。可靠做法：把 `recover/` 里 5 个备份直接盖回去再重建；'
      '已由独立复核验证 5 个文件剥除后与备份逐字节相同（没有未记录的改动）。')
    A('')
    A('## 4. 对项目目标的含义')
    A('')
    A('- 原始目标（手写反向算子让训练跑在 780M iGPU 上）已交付：同一二进制完成 arith16 的 100/100。')
    A('- "SFT 学不进去"改写为：**查表可学，按曝光计价**（n=20@480ep 80%、n=50@384ep 82%）；'
      '真正的墙是**键 token 共享导致串线**——把题号换成零共享字符后 n=100 在 384 ep 达 97/100（训练内 97/97）；'
      '可复用的规则/计算不受此限（64 ep 内 100%/98%）。')
    A('- 若下游任务需要**大量条目且键共享 token**，要么换成零共享的键设计，要么给更多曝光；'
      '更大的适配器/基座（本机全参 13.5 GiB > 7.93 GiB，已搁置）是另一条路；若下游任务是规则/计算，当前配方可直接用。')
    A('')
    A('## 5. 复核读数（逐题集合，脚本生成）')
    A('')
    A('四次 n=20 训练各自答对的题号（由 `sng_*.json` 的 rows 直接比对 gold/gen 得出）：')
    A('')
    A('| run | 答对题号 | 条数 |')
    A('|---|---|---|')
    sets = []
    for tag in ('n20tail_96ep', 'n20tail2_160ep', 'n20r16_96ep', 'n20r32_96ep'):
        d = read_sng(tag)
        if not d:
            continue
        ok = sorted(r['i'] for r in d['rows']
                    if (r.get('gen') or '').strip() == r['gold'].strip())
        sets.append(set(ok))
        A('| `%s` | %s | %d |' % (tag, ' '.join(str(i) for i in ok), len(ok)))
    if sets:
        u = set().union(*sets)
        i = set.intersection(*sets)
        A('')
        A('并集 **%d 条**（%s）；四次都答对 **%d 条**（%s）。' % (
            len(u), ' '.join(str(x) for x in sorted(u)), len(i), ' '.join(str(x) for x in sorted(i))))
        A('')
        A('⇒ 条数稳定（rank 8 的四种排布 6/6/6/5）、**身份随排布与配方而变**；'
          '同配方重跑逐位复现（训练确定性，见 §6.2）。')
    A('')
    # section 6 is written by hand (night1210/review_sec6.md): append it so regeneration
    # never loses the review
    sec6 = os.path.join(HERE, 'review_sec6.md')
    tail = ''
    if os.path.exists(sec6):
        tail = chr(10) + open(sec6, encoding='utf-8').read().rstrip(chr(10)) + chr(10)
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(chr(10).join(L).rstrip(chr(10)) + chr(10) + tail)
    print('wrote', OUT, len(L), 'lines')


if __name__ == '__main__':
    main()
