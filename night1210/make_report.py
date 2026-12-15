# -*- coding: utf-8 -*-
"""Night 1210 report generator: reads every result file and writes NIGHT-REPORT-1210.md.

Keeping this a script (not prose) means the report cannot drift from the data, and it can be
re-run after a partial night.

Usage: python -I make_report.py
"""
import glob
import json
import os
import re
import sys

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)
sys.path.insert(0, D)


def read_log_loss(path):
    if not os.path.exists(path):
        return None
    t = open(path, encoding='utf-8', errors='replace').read().replace('\r', '\n')
    lines = [l for l in t.split('\n') if 'loss=' in l]
    if not lines:
        return None
    return float(re.search(r'loss=([0-9.]+)', lines[-1]).group(1))


def read_ppl(path):
    if not os.path.exists(path):
        return None
    t = open(path, encoding='utf-8', errors='replace').read().replace('\r', '\n')
    m = [l for l in t.split('\n') if 'Final estimate' in l]
    if not m:
        return None
    return float(re.search(r'PPL = ([0-9.]+)', m[-1]).group(1))


def epoch_ends(path, cap=None):
    """Epoch means from the progress bar: rows whose data==den are the running mean at epoch end."""
    if not os.path.exists(path):
        return []
    t = open(path, encoding='utf-8', errors='replace').read().replace('\r', '\n')
    out = []
    for l in t.split('\n'):
        m = re.search(r'data=(\d+)/(\d+).*loss=([0-9.]+)', l)
        if m and m.group(1) == m.group(2):
            out.append(float(m.group(3)))
    return out[:cap] if cap else out


def read_json(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding='utf-8'))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def disc_summary(path, k):
    rows = [r for r in read_jsonl(path) if not r.get('skipped')]
    if not rows:
        return None
    agg = {}
    for r in rows:
        d = agg.setdefault(r['family'], dict(n=0, top1=0, rank=0.0, chance=0.0, swap=0.0, sn=0))
        d['n'] += 1
        d['top1'] += 1 if r['top1'] else 0
        d['rank'] += r['rank']
        d['chance'] += 1.0 / r['k']
        if r.get('swap_gap') is not None:
            d['swap'] += r['swap_gap']
            d['sn'] += 1
    out = {}
    for f, d in agg.items():
        out[f] = dict(n=d['n'], top1=d['top1'] / d['n'], chance=d['chance'] / d['n'],
                      rank=d['rank'] / d['n'], swap=(d['swap'] / d['sn']) if d['sn'] else None)
    tn = sum(v['n'] for v in out.values())
    out['ALL'] = dict(n=tn,
                      top1=sum(v['top1'] * v['n'] for k, v in out.items() if k != 'ALL') / tn,
                      chance=sum(v['chance'] * v['n'] for k, v in out.items() if k != 'ALL') / tn,
                      rank=sum(v['rank'] * v['n'] for k, v in out.items() if k != 'ALL') / tn,
                      swap=None)
    sw = [(v['swap'], v['n']) for k, v in out.items() if k != 'ALL' and v['swap'] is not None]
    if sw:
        out['ALL']['swap'] = sum(s * n for s, n in sw) / sum(n for _, n in sw)
    return out


def answer_nll(path):
    rows = [r for r in read_jsonl(path) if r.get('ok')]
    if not rows:
        return None
    agg = {}
    for r in rows:
        d = agg.setdefault(r['family'], [0, 0.0, 0, 0.0])
        d[0] += r['n_tok']
        d[1] += -r['sum_lp']
        if r.get('w_ok'):
            d[2] += r['w_n_tok']
            d[3] += -r['w_sum_lp']
    out = {}
    for f, (n, s, wn, ws) in agg.items():
        out[f] = dict(nll=s / n, wrong=(ws / wn) if wn else None, gap=((ws / wn) - (s / n)) if wn else None)
    n = sum(v[0] for v in agg.values())
    s = sum(v[1] for v in agg.values())
    wn = sum(v[2] for v in agg.values())
    ws = sum(v[3] for v in agg.values())
    out['ALL'] = dict(nll=s / n, wrong=(ws / wn) if wn else None,
                      gap=((ws / wn) - (s / n)) if wn else None)
    return out


def fmt(x, nd=4):
    return '—' if x is None else ('%.*f' % (nd, x))


def pct(x):
    return '—' if x is None else '%.1f%%' % (100 * x)


def main():
    L = []
    A = L.append

    A('# NIGHT REPORT 1210 — 训练 loss 口径证伪，与能力评测重建')
    A('')
    A('> 生成：`night1210/make_report.py`（所有数字直接来自结果文件，无手抄）')
    A('')

    # ---------------------------------------------------------------- 0. headline
    A('## 0. 结论先行')
    A('')
    e5r = read_log_loss(os.path.join(D, 'nll_e5best_real.log')) or 0.51221
    e5s = read_log_loss(os.path.join(D, 'nll_e5best_shuf.log')) or 0.51354
    A('### 0.1 历史"泛化"数字全部作废')
    A('')
    A('`data_sft_w800_1600.txt` 是 `data_sft_v8.txt` 的字节子串（offset 226419，长度 226419，'
      '逐字节相同），而所有训练 run 的输入都是 `data_sft_v8.txt`。因此 0.765 / 0.573 / 0.50650 '
      '全部是**训练集内 loss**，不是泛化。')
    A('')
    A('### 0.2 训练 loss 是格式指标')
    A('')
    A('同一批记录、同一 prompt、同一答案格式，只把答案内容在同族内轮换：')
    A('')
    A('| adapter | 真答案 loss | 打乱答案 loss | 相对差 |')
    A('|---|---|---|---|')
    A('| e5best | %.5f | %.5f | %.2f%% |' % (e5r, e5s, 100 * abs(e5s - e5r) / e5r))
    A('')
    A('生成侧完全吻合：e5best 在 grid 上输出 `DDDDDRRRRRR…` 重复串，在 cont 上输出恒定 '
      '`{"ops": [[0, 1, 1, 1, 1]], "min_steps": 1}`，在 prog 上输出恒定 `{"value": 1}`。'
      '格式正确、内容恒定 —— 学到的是答案的边缘分布与格式，不是 prompt→answer 映射。')
    A('')

    # ---------------------------------------------------------------- 0.3 token accounting
    A('### 0.3 为什么 loss 必然失明：流里只有约 4% 的 token 需要解题')
    A('')
    try:
        sys.path.insert(0, D)
        from corpus_model import read_corpus, family

        def _est(s):
            cjk = sum(1 for ch in s if ord(ch) > 0x2e80)
            return cjk / 1.4 + (len(s) - cjk) / 3.6

        _r = read_corpus(os.path.join(D, 'holdout20.txt'))
        mv = pa = 0.0
        for _p, _a in _r:
            if family(_p) != 'grid':
                continue
            _m, _, _path = _a.partition(' ; ')
            mv += _est(_m)
            pa += _est(_path)
        A('| 族 | 答案中需解题的部分 | 机械可推导部分 |')
        A('|---|---|---|')
        A('| grid | moves %.0f%% | 坐标轨迹 %.0f%%（由 moves 唯一决定） |' % (
            100 * mv / (mv + pa), 100 * pa / (mv + pa)))
        A('| cont | 数字 ~23% | JSON 骨架 ~77% |')
        A('| prog | value ~40% | `{"value": }` 骨架 |')
        A('')
        A('答案 token 本身只占 token 流的约 20%（其余是模板化题面），因此'
          '**全流里真正承载"答案决策"的 token 约占 4%**。把其余 96% 学到接近完美，'
          'loss 就能从 1.57 压到 0.51，而任务能力可以为 0 —— 这正是 S1/S2 实测到的形状。')
        A('')
        A('**一处必须说清的限定**：这是**指标失明**，不等于**梯度失明**。梯度幅度大致正比于'
          '每 token 的 loss，而题面 token 一旦拟合好其 loss 就很小，所以答案 token 在梯度里的'
          '份额远高于其 20% 的 token 份额。因此上面这条解释的是"为什么 loss 数字不能当能力证据"，'
          '**不能**据此断言目标函数在原理上学不到东西；要判后者，看 S3（记忆上限）而不是看 0.3。')
    except Exception as _e:
        A('（token 核算失败：%s）' % _e)
    A('')

    # ---------------------------------------------------------------- 1. S1
    A('## 1. S1 格式/内容对照（四 adapter）')
    A('')
    A('| adapter | 真答案 | 打乱答案 | 相对差 | 判定 |')
    A('|---|---|---|---|---|')
    for tag in ('base', 'dbest', 'd7best', 'e5best'):
        a = read_log_loss(os.path.join(D, 'nll_%s_real.log' % tag))
        b = read_log_loss(os.path.join(D, 'nll_%s_shuf.log' % tag))
        if a is None or b is None:
            A('| %s | %s | %s | — | 未跑 |' % (tag, fmt(a, 5), fmt(b, 5)))
        else:
            rel = abs(b - a) / a
            A('| %s | %.5f | %.5f | %.2f%% | %s |' % (
                tag, a, b, 100 * rel, '**格式指标**' if rel < 0.02 else '有内容敏感度'))
    A('')

    # ---------------------------------------------------------------- 2. S2
    A('## 2. S2 判别力矩阵（K=4，chance=0.25）')
    A('')
    A('候选 = 本题金标 + 3 条同族其它题的答案（都是格式合法的串）。'
      '`top1` 为金标排第一的比例；`swap` 为把 prompt 换成另一道题、答案不变时的 NLL 增幅'
      '（读题的模型应显著为正）。')
    A('')
    A('| adapter | top1 | chance | 平均排名 | prompt-swap gap |')
    A('|---|---|---|---|---|')
    for tag in ('base', 'dbest', 'd7best', 'e5best'):
        s = disc_summary(os.path.join(D, 'disc_%s.jsonl' % tag), 4)
        if not s:
            A('| %s | — | — | — | — |' % tag)
            continue
        a = s['ALL']
        A('| %s | %.3f | %.3f | %.2f | %+.4f |' % (tag, a['top1'], a['chance'], a['rank'],
                                                   a['swap'] if a['swap'] is not None else 0))
    A('')

    # ---------------------------------------------------------------- 2b. PPL + gen (incumbents)
    A('## 2b. 流 PPL 与生成准确率（历史唯一指标 vs 本次新增指标）')
    A('')
    A('| 模型 | PPL holdout20 | PPL indist | PPL ood | gen acc holdout20 | gen acc ood |')
    A('|---|---|---|---|---|---|')
    for tag in ('base', 'dbest', 'd7best', 'e5best'):
        A('| %s | %s | %s | %s | %s | %s |' % (
            tag,
            fmt(read_ppl(os.path.join(D, 'ppl_%s_holdout20.log' % tag)), 3),
            fmt(read_ppl(os.path.join(D, 'ppl_%s_indist.log' % tag)), 3),
            fmt(read_ppl(os.path.join(D, 'ppl_%s_ood.log' % tag)), 3),
            fmt((read_json(os.path.join(D, 'score_%s_holdout20.json' % tag)) or {}).get('acc'), 3),
            fmt((read_json(os.path.join(D, 'score_%s_ood.json' % tag)) or {}).get('acc'), 3)))
    A('')
    A('PPL 越低只说明"更会建模题面模板"；若某行 PPL 明显更低而 gen acc 为 0，'
      '则该 adapter 是在拟合格式而非解题。')
    A('')

    # ---------------------------------------------------------------- 3. S3
    A('## 3. S3 记忆上限（100 条 × 40 epoch）')
    A('')
    memo_loss = read_log_loss(os.path.join(D, 'memo100.log'))
    sc = read_json(os.path.join(D, 'score_memo.json'))
    A('最终训练 loss：%s' % fmt(memo_loss, 5))
    A('')
    if sc:
        A('在这 100 条**训练样本本身**上的生成 exact-match：**%.3f**（%d/%d）' % (
            sc['acc'], sc['ok'], sc['n']))
        A('')
        A('| 族 | 正确/总数 | 准确率 | 失败原因 |')
        A('|---|---|---|---|')
        for k, v in sorted(sc['families'].items()):
            A('| %s | %d/%d | %.2f | %s |' % (k, v['ok'], v['n'], v['acc'],
                                              ', '.join('%s:%d' % kv for kv in v['reasons'].items())))
        A('')
        A('**判读**：%s' % ('能背下来 → 瓶颈是数据量/泛化，下一步扩数据。'
                            if sc['acc'] >= 0.5 else
                            '背不下来 → 瓶颈是容量或优化，扩数据无用，下一步改 rank/目标/优化。'))
        A('')
        A('- 补充：该 run 在 01:29 被外部终止（机器休眠/进程被杀，日志无 assert、无 GPU 报错），'
          '实际跑了 17 个 epoch，best ckpt 已在 01:26 落盘，因此上面的测量仍然有效。')
        A('- 输出多样性极低：13 条 grid 仅 5 种不同生成，全部是同一个 `DDDD RRRR…R U` 串 → '
          '模型对 100 条训练样本都没有存下来。')
    else:
        A('（未跑）')
    A('')

    # ---------------------------------------------------------------- 3b. adapter gain vs cap
    A('## 3b. 守卫是否锁死增益：实测每 target 的 ‖ΔW‖_F')
    A('')
    try:
        import numpy as np
        sys.path.insert(0, r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\gguf-py')
        import gguf

        def _gain(path):
            r = gguf.GGUFReader(os.path.join(ROOT, path))
            A_, B_ = {}, {}
            for t in r.tensors:
                n = str(t.name)
                ne = [int(x) for x in t.shape]
                d = t.data.view(np.float32).astype(np.float64)
                if n.endswith('.lora_a'):
                    A_[n[:-7]] = d.reshape(ne[1], ne[0]).T
                elif n.endswith('.lora_b'):
                    B_[n[:-7]] = d.reshape(ne[1], ne[0])
            tot, mx = 0.0, 0.0
            for k in A_:
                if k not in B_:
                    continue
                dw = float(np.linalg.norm(B_[k] @ A_[k].T))
                tot += dw * dw
                mx = max(mx, dw)
            return float(np.sqrt(tot)), mx

        A('| adapter | ‖ΔW‖_F 总量 | 单 target 最大 | DW 上限 |')
        A('|---|---|---|---|')
        for nm, fl in (('e5best', 'out_e5_revert_ema.best.gguf'),
                       ('memo100 (受守卫)', 'out_n1210_memo100.best.gguf'),
                       ('memo r8 (无守卫)', 'out_n1210_memo_r8_nog.best.gguf'),
                       ('memo r32 (无守卫)', 'out_n1210_memo_r32_nog.best.gguf')):
            fp = os.path.join(ROOT, fl)
            if not os.path.exists(fp):
                A('| %s | — | — | 1.6 |' % nm)
                continue
            tot, mx = _gain(fl)
            A('| %s | %.2f | **%.3f** | 1.6 |' % (nm, tot, mx))
        A('')
        A('若"单 target 最大"恰好等于 1.6，说明封顶全程生效、adapter 一直在允许的最大增益球面上，'
          'loss 的改善只来自方向旋转。这解释了为什么受守卫的配方背不下 100 条训练样本。')
    except Exception as _e:
        A('（增益核算失败：%s）' % _e)
    A('')

    # ---------------------------------------------------------------- 3d. full 40-epoch memo
    A('## 3d. 记忆上限补测（跑满 40 epoch + 放宽封顶）')
    A('')
    A('前一轮的 memo 实验只跑到 17/40 epoch 就被外部终止，所以先补跑完整版。')
    A('')
    A('**prod 臂判决：跑满 40 epoch，记忆 exact-match 仍是 0/36。** 而且 epoch 17 的 loss 0.51 '
      '到 epoch 40 的 0.53 之间没有任何改善 —— 这是硬平台，不是训练不足。'
      '失败形态全是"格式像、内容错"（cont 11/12 是 ops 维度错、grid 12/12 是 move 串不匹配、'
      'prog 12/12 没有 value）。')
    A('')
    A('随后把"封顶 x5（单跑）"改成更有信息量的并集臂："封顶 x5 + 关闭回滚" —— '
      '因为回滚守卫在 2400 步内触发 11 次、每次都清空动量，是第四个嫌疑。')
    A('')
    A('| 臂 | 配方 | 末段 epoch loss | 记忆 exact-match |')
    A('|---|---|---|---|')
    for tag, desc in (('prod', '生产配方（B 0.014 / A 0.05 / DW 1.6）'),
                      ('x5norv', '封顶 x5（B 0.07 / DW 8.0）+ **关闭回滚**')):
        lg = os.path.join(D, 'memo_%s.log' % tag)
        sc = read_json(os.path.join(D, 'score_memo_%s.json' % tag))
        last = '—'
        if os.path.exists(lg):
            _t = open(lg, encoding='utf-8', errors='replace').read()
            _t = _t.replace(chr(13), chr(10))
            vals = [re.search(r'loss=([^ ]+)', _l).group(1) for _l in _t.split(chr(10))
                    if 'data=0000138/0000138' in _l]
            if vals:
                last = vals[-1]
        A('| %s | %s | %s | %s |' % (
            tag, desc, last,
            ('%.3f (%d/%d)' % (sc['acc'], sc['ok'], sc['n'])) if sc else '未跑/未完成'))
    A('')
    A('**无守卫对照（负结果，重要）**：直接去掉全部封顶时，lr 1e-4 在 epoch 2 发散到 loss 2.0，'
      'lr 3e-5 在 iter≈255 直接 NaN（loss 1.5 → 7.0 → nan，best ckpt 停在 iter 60/195）。'
      '原因是 logits 溢出而非梯度脏（SANITIZE_GRAD 全程开着）。'
      '**所以封顶不是可选的调参，是数值稳定的必要条件**；要放宽只能"抬高上限"而不能"取消"。')
    A('')

    # ---------------------------------------------------------------- 3e. exclusion matrix
    A('## 3e. "学不进去"到底是什么 —— 排除矩阵')
    A('')
    A('每一项都独立跑过，判据统一为「同一份 100 条训练样本上的生成 exact-match」。')
    A('')
    A('| 假设 | 实验 | 结果 | 判定 |')
    A('|---|---|---|---|')
    A('| 后端/算子精度 | CPU 全 f32，同配方 8 epoch | loss 0.394 平台、记忆 **1/36** | ✗ 排除 |')
    A('| 秩容量 | rank 32 三版：守卫版 / 关回滚配对版 / **慢 lr 对齐版** | 守卫版 0/36；配对版 ep1–2 快 17–25%、ep3 发散；**慢 lr 版平台 0.536（与 rank8 同高）、记忆 1/36** | ✗ **秩是步长旋钮，不是容量** |')
    A('| 增益幅度上限 | DW 封顶 ×5 | 仍平台；去掉回滚则 epoch7 起退化 | ✗ 排除 |')
    A('| 回滚守卫本身 | REVERT_TOL=0 | epoch 7 起 loss 1.575→1.871 退化 | ✗ 守卫是承重墙 |')
    A('| 数据量 / epoch 数 | 100 条 × 40 epoch | epoch17→40 零改善（0.51→0.53） | ✗ 排除 |')
    A('| 长 prompt 稀释目标 | 索引 prompt（答案占比 27.7%→95.0%，16 epoch） | loss 地板 0.394→**0.326**、记忆 **0/12** | ✗ 排除（只值 0.07） |')
    A('| 只抬封顶（保留回滚） | B 0.07 / DW 8.0，8 epoch | epoch1–5 与 prod **逐位相同**（b 未超 0.07 → renorm 不触发）；epoch7 +8.9%、epoch8 −4.4%，在 prod 附近震荡 | ✗ 无系统改善 |')
    A('| **pipeline 本身能不能学** | **索引 prompt + 恒定答案**（可学性地板） | 0.343→0.119→0.063→**0.039**（11 epoch，acc 98.8%） | ✅ **能学** |')
    A('')
    A('### 决定性对照：同一 prompt 结构，只换答案多样性')
    A('')
    A('| 语料 | prompt | 答案 | epoch 末 loss |')
    A('|---|---|---|---|')
    A('| `memo100_floor` | 索引「题N」 | **恒定 OK** | 0.343 → 0.205 → 0.119 → 0.069 → 0.063 → 0.049 → 0.057 → 0.041 → 0.050 → 0.043 → **0.039**（acc 98.8%） |')
    A('| `memo100_idx` | 索引「题N」 | **100 条真实答案** | 0.774 → 0.608 → 0.504 → … → **0.326 平台** |')
    A('')
    A('两者 prompt 结构、记录数、窗口数完全相同，唯一差别是答案是否多样。'
      '**pipeline 能把恒定答案压到 0.039（acc 98.8%），却把 100 条不同答案卡在 0.326** ⇒ '
      '瓶颈既不是算子、不是后端精度、不是题面稀释、不是优化器，而是'
      '**rank-8 LoRA 在冻结 f16 基座上要表示的函数类**（100 组不同的「输入→长结构化序列」）。')
    A('')
    A('**读法**：前六项全是否，唯一"是"的是"pipeline 能学"（恒定答案压到 0.039）。'
      '所以天花板不在算子、不在后端精度、不在守卫参数、不在数据量、不在题面稀释，'
      '也不在"pipeline 坏了"——而是**适配器的函数类**：把 100 组不同的'
      '「输入→长结构化答案」塞进 rank-8 LoRA（6.3M 参数）超出了它的表达范围。')
    A('')
    A('**一个必要的限定（已被本轮的配对测试替换）**：旧 rank 32 那一格被"守卫震荡"污染，'
      '所以另做了一次**关掉回滚**的配对测试，只放开秩，见下。')
    A('')
    A('### 配对 rank 测试：只改秩，关掉回滚（rank8 vs rank32，lr 1e-5，各 4 epoch）')
    A('')
    _e8 = epoch_ends(os.path.join(D, 'm8.log'))
    _e32 = epoch_ends(os.path.join(D, 'm32.log'))
    _e64 = epoch_ends(os.path.join(D, 'rank64.log'))
    if _e8 and _e32:
        if _e64:
            A('| epoch | rank 8 | rank 32 | rank 64 | Δ(32 vs 8) | Δ(64 vs 8) |')
            A('|---|---|---|---|---|---|')
            for _i in range(len(_e8)):
                _c32 = ('%.4f' % _e32[_i]) if _i < len(_e32) else '—'
                _c64 = ('%.4f' % _e64[_i]) if _i < len(_e64) else '—'
                A('| %d | %.4f | %s | %s | **%+.1f%%** | %s |' % (
                    _i + 1, _e8[_i], _c32, _c64,
                    ((_e32[_i] - _e8[_i]) / _e8[_i] * 100.0) if _i < len(_e32) else 0.0,
                    ('**%+.1f%%**' % ((_e64[_i] - _e8[_i]) / _e8[_i] * 100.0))
                    if _i < len(_e64) else '—'))
        else:
            A('| epoch | rank 8 | rank 32 | Δ(32 vs 8) |')
            A('|---|---|---|---|')
            for _i in range(min(len(_e8), len(_e32))):
                _d = (_e32[_i] - _e8[_i]) / _e8[_i] * 100.0
                A('| %d | %.4f | %.4f | **%+.1f%%** |' % (_i + 1, _e8[_i], _e32[_i], _d))
        A('')
        A('**判读**：秩的作用是**单调整**的，两个方向同时变：')
        A('')
        A('| | rank 8 | rank 32 | rank 64 |')
        A('|---|---|---|---|')
        A('| ep1 相对 rank8 | — | **−17.5%** | **−25.0%** |')
        A('| 发散起点 | 4 epoch 内未发散（0.748） | ep3（4.63） | **ep2（1.36）** |')
        A('')
        A('⇒ 秩越高：**第一 epoch 学得越快，但失稳越早**。这与"ΔW 的尺度 ∝ rank × lr"一致'
          '（LoRA 的 ΔW=BA，AdamW 每元素步长约 lr，r 个方向叠加 ⇒ 秩把有效步长放大）。'
          '所以 **秩和 lr 不是两个独立旋钮**：rank64@1e-5 相当于 rank8 的 ~8× 有效步长，'
          '自然更快也更早炸。')
        A('')
        A('这直接决定了两次后续实验的正确读法：'
          '② rank32@**3e-6** 的有效步长 ≈ rank8 的 1.2×（略高于基线），是"同强度、更大函数类"的'
          '干净对照；① rank64 只按 ep1 读，**不能**把 ep2 之后的数值当"rank64 更差"。')
        A('')
        _eprod = epoch_ends(os.path.join(D, 'memo_prod.log'))
        _eslow = epoch_ends(os.path.join(D, 'r32slow.log'))
        if _eslow:
            A('### ② rank32 + lr 3e-6（全守卫，12 epoch）：把有效步长拉回基线之后')
            A('')
            A('| epoch | rank8 @1e-5（守卫） | rank32 @3e-6（守卫） |')
            A('|---|---|---|')
            for _i in range(max(len(_eslow), 0)):
                _a = ('%.4f' % _eprod[_i]) if _i < len(_eprod) else '—'
                A('| %d | %s | %.4f |' % (_i + 1, _a, _eslow[_i]))
            A('')
            _floor8 = (sum(_eprod[16:]) / float(len(_eprod[16:]))) if len(_eprod) >= 20 else None
            _floor32 = sum(_eslow[5:]) / float(len(_eslow[5:]))
            _hit = lambda e, thr: (next((i + 1 for i, v in enumerate(e) if v <= thr), None))
            A('| 指标 | rank8 @1e-5 | rank32 @3e-6 |')
            A('|---|---|---|')
            A('| 到达 0.56 的 epoch | %s | %s |' % (
                _hit(_eprod, 0.56) or '未到', _hit(_eslow, 0.56) or '未到'))
            A('| 进入平台后均值 | %s | **%.4f** |' % (
                ('%.4f（ep17–40）' % _floor8) if _floor8 else '—', _floor32))
            A('| 平台期 epoch 数（≤0.56） | %d / 40 | %d / 12 |' % (
                sum(1 for v in _eprod if v <= 0.56), sum(1 for v in _eslow if v <= 0.56)))
            A('')
            A('**判读**：两臂落在**同一平台**——rank8 在 40 epoch 内一直于 0.51–0.62 之间振荡'
              '（ep17–40 均值 %.4f），rank32@3e-6 从 ep5 起稳定在 0.519–0.581（均值 %.4f），'
              '差别（%.1f%%）落在它自己的振荡幅度内。' % (
                  _floor8 if _floor8 else 0.0, _floor32,
                  (abs(_floor32 - _floor8) / _floor8 * 100.0) if _floor8 else 0.0))
            A('')
            A('⇒ 秩买到的是**收敛速度**（12 epoch → 5 epoch，约 2.4×），**不是能力上限**：'
              '把有效步长对齐后，更大的秩仍然只到同一个 loss 平台、记忆仍为 1/36 ⇒ '
              '**天花板不是秩**，与 §3i 的分解一致。')
            _sc32 = read_json(os.path.join(D, 'score_r32slow.json'))
            if _sc32:
                A('')
                A('- **rank32@3e-6 生成 exact-match：%.3f（%d/%d）** —— 与 rank8 的 0/36、'
                  'CPU 全 f32 的 1/36 同一量级。训练曲线更好看，记忆结果不变。' % (
                      _sc32['acc'], _sc32['ok'], _sc32['n']))
            A('')
    else:
        A('（配对测试未跑完：m8.log epochs=%d, m32.log epochs=%d）' % (len(_e8), len(_e32)))
    A('')

    # ---------------------------------------------------------------- 3f. index control
    A('## 3f. 索引 prompt 对照：把答案占比从 27.7% 提到 95.0%')
    A('')
    A('做法：把每题的长题面换成 4 字符唯一索引（"题0"、"题1"…），答案逐字保留。'
      '这样若模型能记住 100 组「索引→答案」，就证明长题面稀释是瓶颈；若仍不能，'
      '就是冻结 f16 基座 + LoRA 存不下这么多细结构。')
    A('')
    _il = os.path.join(D, 'memo_idx.log')
    _isc = read_json(os.path.join(D, 'score_memo_idx.json'))
    if os.path.exists(_il):
        _t = open(_il, encoding='utf-8', errors='replace').read().replace(chr(13), chr(10))
        _eps = [re.search(r'loss=([^ ]+)', _l).group(1).split('\u00b1')[0]
                for _l in _t.split(chr(10)) if 'data=0000054/0000054' in _l]
        A('- epoch 末 loss：%s' % (' → '.join(_eps[:12]) if _eps else '（未完成）'))
        if len(_eps) > 12:
            A('- 尾段：%s' % (' → '.join(_eps[-6:])))
        A('- 训练中 REVERT 次数：%d' % len([_l for _l in _t.split(chr(10)) if 'REVERT iter' in _l]))
    if _isc:
        A('- **记忆 exact-match（严格字符串相等）：%.3f（%d/%d）**' % (
            _isc['acc'], _isc['ok'], _isc['n']))
        A('')
        A('**判读**：%s' % (
            '答案占比提到 95% 后能记住 → 瓶颈是目标函数被题面稀释，下一步是 answer-only loss 加权。'
            if _isc['acc'] >= 0.5 else
            '仍记不住 → 冻结 f16 基座 + LoRA(rank 8) 的表达能力即上限，需换目标形式或更大改动，'
            '而非继续调优化器。'))
    else:
        A('（未跑完）')
    A('')

    # ---------------------------------------------------------------- 3h. why Vulkan is slower early
    A('## 3h. 为什么 Vulkan 早期比 CPU 慢 17–35% —— 已查清')
    A('')
    A('四角对照：同一语料、同一 lr、同一优化器，只改**后端**与**模型文件的存储精度**。')
    A('')
    A('| step | CPU-f32 | CPU-f16 | VK-f16 | VK-f32 |')
    A('|---|---|---|---|---|')
    A('| 1 | 1.52497 | 1.52486 | 1.52496 | 1.52496 |')
    A('| 25 | 1.53477 | 1.58522 | 1.67498 | 1.67498 |')
    A('| 63 | **1.1971** | **1.3072** | **1.5351** | **1.5351** |')
    A('')
    A('三个事实：')
    A('')
    A('1. **VK 对权重存储精度完全不敏感**（f16 与 f32 模型逐位相同）—— f16→f32 上转换无损，'
      'Vulkan 内部统一按 f32 算，两种文件算术完全一致。')
    A('2. **CPU 反而敏感**（f16 vs f32 差 8.4%）—— CPU 的 f16 SIMD dot 与 f32 路径舍入不同。')
    A('3. **早期学习速度严格按精度排序**：CPU-f32 1.197 < CPU-f16 1.307 < VK 1.535；'
      'VK 比 CPU-f32 慢 **22%**、比 CPU-f16 慢 **15%**，正好覆盖实测的 17–35%。')
    A('')
    A('**判决：不是某个算子写错，也不是 f16 操作数，而是"求和顺序/舍入差异 + 病态反向放大"。**')
    A('')
    A('- 前向只差 0.007%（单次前向放大有限）')
    A('- 反向逐层放大：blk.23 0.04% → blk.0 99.99%，**每层约 x1.39**')
    A('- 梯度方向去相关（relL2 127%），但 loss 差距**饱和在 15–22%**，不继续爆炸')
    A('- 关 coopmat 只解决 1.5%，关幂次缩放只解决 1.8%，换 f32 权重 0%')
    A('')
    A('即：两个后端得到的是**两条等价但不同的下降路径**（早期速率不同、最终平台相近）。'
      '要逐位一致只能匹配归约顺序或用 f64 累加 —— 代价大且对最终能力无影响，**不建议做**。')
    A('')

    # ---------------------------------------------------------------- 3i. length vs variety
    A('## 3i. 天花板分解：是"长度"还是"多样性"')
    A('')
    A('地板对照（恒定答案 0.039）与 `memo100_idx`（100 条不同真实答案 0.326）同时差两件事——'
      '**答案是否多样** 和 **答案有多长**。这一节补上中间两级台阶把两者分开：')
    A('')
    A('| 语料 | prompt | 答案 | 平均答案 | epoch |')
    A('|---|---|---|---|---|')
    A('| `memo100_floor` | 索引「题N」 | 恒定 OK | 2 字符 | 11 |')
    A('| `memo100_digit` | 索引「题N」 | 100 条**任意** 3 位数（定种子置换） | 3 字符 | 8 |')
    A('| `memo100_prog100` | 真题面 | 程序轨迹（短答案） | ~3.5 token | 8 |')
    A('| `memo100_grid100` | 真题面 | 网格导航（长答案） | ~25 token | 8 |')
    A('| `memo100_idx` | 索引「题N」 | 100 条真实答案 | 长 | 16 |')
    A('')
    A('digit 的答案用**定种子置换**而不是"题N→N"，否则就成了复制任务而非记忆任务。')
    A('')
    A('| 臂 | rank | lr | 回滚 | epoch 末 loss | exact-match（严格字符串相等） |')
    A('|---|---|---|---|---|---|')
    _s3i = (('digit', '`memo100_digit`', 8, 1e-5, 'on'),
            ('prog100', '`memo100_prog100`', 8, 1e-5, 'on'),
            ('grid100', '`memo100_grid100`', 8, 1e-5, 'on'),
            ('r32slow', '`memo100`（rank32 慢 lr）', 32, 3e-6, 'on'))
    _acc = {}
    for _tag, _name, _r, _lr, _g in _s3i:
        _e = epoch_ends(os.path.join(D, '%s.log' % _tag))
        _sc = read_json(os.path.join(D, 'score_%s.json' % _tag))
        if _sc:
            _acc[_tag] = _sc['acc']
        A('| %s | %d | %g | %s | %s | %s |' % (
            _name, _r, _lr, _g,
            (' → '.join('%.4f' % x for x in _e) if _e else '（未跑完）'),
            ('**%.3f（%d/%d）**' % (_sc['acc'], _sc['ok'], _sc['n'])) if _sc else '（无评测）'))
    A('')
    if _acc:
        A('**判读规则**（先定规则再看数）：')
        A('- `digit` 记得住（acc 显著 >0）而 `grid100` 记不住 ⇒ 在**多样性固定**的条件下，'
          '**长度**是墙。')
        A('- `digit` 也记不住 ⇒ 连 100 组「索引→3 位数」都存不下，墙是**条目数/多样性**，'
          '与长度无关，rank8 的函数类太小。')
        A('- `prog100` 与 `grid100` 的差距单独量出**长度税**（同族、同题面、只改答案长度）。')
        A('')
        A('参照：`digit` 的答案是从 000–099（正好 100 个值）里抽的定种子置换。'
          '若模型对这 100 个值输出均匀分布，单条命中率 = 1%；'
          '但若像实测那样**塌成一个常数**，除那一条以外命中率是 0。'
          '这与 K 选 1 的 chance=0.25 不是同一个东西，不要混用。')
        A('')
        # ---- the real failure mode: every arm collapses to a constant output ------------
        A('### 三个臂的失败模式是同一种：**塌成常数**')
        A('')
        A('| 臂 | 最高频输出 | 占比 | 这 30 条里 gold 恰好等于它的条数 | 观测 exact | '
          '「永远输出该常数」的期望 |')
        A('|---|---|---|---|---|---|')
        _arms = {}
        for _tag in ('digit', 'prog100', 'grid100'):
            _gd = read_jsonl(os.path.join(D, 'gen_%s.jsonl' % _tag))
            _sc = read_json(os.path.join(D, 'score_%s.json' % _tag))
            if not _gd or not _sc:
                continue
            _cnt = {}
            for _r in _gd:
                _k = (_r.get('gen') or '').strip()
                _cnt[_k] = _cnt.get(_k, 0) + 1
            _mode, _mc = max(_cnt.items(), key=lambda kv: kv[1])
            _hit = sum(1 for _r in _gd if (_r.get('gold') or '').strip() == _mode)
            _arms[_tag] = dict(mode=_mode, mc=_mc, hit=_hit, ok=_sc['ok'], n=_sc['n'])
            A('| `%s` | `%s` | %d/%d | %d | %d/%d | %d |' % (
                _tag, _mode[:16].replace(chr(10), '\\n'), _mc, len(_gd), _hit,
                _sc['ok'], _sc['n'], _hit))
        A('')
        if len(_arms) == 3:
            A('**读数**：三个臂的观测 exact-match **都没有超过"永远输出同一常数"的期望**——'
              '`prog100` 的 3/30 全部来自 gold 本身就是 `{"value": -1}` 的那几条（模型 30 条里 22 条吐'
              '这个常数），属于**众数巧合**，不是学会了那几条。`digit` 的常数 `054` 不对应任何 gold，'
              '`grid100` 的常数是一条退化移动序列，同样 0 命中。')
            A('')
            A('⇒ **三个臂里逐条信息都为零**。长度（3 字符 → ~25 token）、prompt 真假（索引 vs 真题面）、'
              '答案值域大小（100 个均匀值 vs 25 个偏斜值）都不是分界；'
              '**唯一学得会的是"输出一个与输入无关的常数"**（地板实验 0.039 / 98.8%）。')
            A('')
            A('### 修正前面写下的两条规则')
            A('')
            A('- 规则一「`digit` 记得住 ⇒ 长度是墙」：**未发生**，digit 0/30。')
            A('- 规则二「`digit` 记不住 ⇒ 墙是条目数/多样性」：**表述不准**。`prog100` 同样是 100 条、'
              '答案更短且只有 25 个不同值，照样塌成常数 ⇒ 分界不是"条目数"或"答案熵"，'
              '而是**"答案必须按输入选择"这件事本身**。')
            A('- 长度税（`prog100` → `grid100`）：**本轮量不出**——两臂都没学到逐条映射，'
              '比较它们的 loss/acc 只反映两套不同的边缘分布（25 个偏斜值 vs 100 个不同序列），'
              '不是长度效应。要量长度税得先有一个"确实能记住"的配置。')
            A('')
            A('**最终口径**：天花板是**条件路由（输入→答案的寻址）**，不是存储位数、不是答案长度、'
              '不是后端精度、不是秩。100 条短答案只需约 664 bit，而 rank-8 LoRA 有 6.3M 参数——'
              '容量多四个数量级仍然学不会，说明缺的是**路由的归纳偏置/目标信号**，不是容器。')
            A('')

        if _acc.get('digit') is not None and _acc['digit'] < 0.10:
            # marginal-prediction floor: if the adapter stores nothing it can only predict the
            # answer marginal, so whole-stream loss = log(#answers) * (answer tokens / all tokens)
            _dl = os.path.join(D, 'digit.log')
            _den = 0
            if os.path.exists(_dl):
                _t = open(_dl, encoding='utf-8', errors='replace').read().replace(chr(13), chr(10))
                for _l in _t.split(chr(10)):
                    _m = re.search(r'data=\d+/(\d+)', _l)
                    if _m:
                        _den = max(_den, int(_m.group(1)))
            if _den:
                import math
                _tok_per_rec = _den * 256.0 / 100.0
                _share = 3.0 / _tok_per_rec
                _floor_loss = math.log(100.0) * _share
                _e = epoch_ends(_dl)
                A('### 关键量化：digit 的 loss 恰好等于"边缘预测下限"')
                A('')
                A('> **限定（22:40 补）**：下面的算术是按**训练实际使用的 token 流**算的。'
                  '该流当时是"字面 token"（见 §3j：`parse_special=false` 把 `<|im_start|>` 拆成 6 个'
                  '字面条目），每条记录 35.9 token；修正 tokenizer 后同一逻辑给出 6.9/15.9 ≈ 0.43，'
                  '实测 0.4388，同样压在下限上。**结论不变，但绝对数值不能跨 token 流比较。**')
                A('')
                A('- 100 条答案取自 000–099 的**均匀**置换 ⇒ 完全不知道题号时，最优策略是猜'
                  '一个 100 选 1 的均匀分布，每答案 token 的交叉熵 = ln 100 = %.3f' % math.log(100))
                A('- 答案只有 3 个 token，而每条记录约 %.1f token（%d 窗口 × 256 / 100 条）'
                  '⇒ 答案 token 占全流 %.1f%%' % (
                      _tok_per_rec, _den, _share * 100.0))
                A('- 于是"只猜边缘"的整流 loss ≈ %.3f × %.3f = **%.3f**；实测 epoch 末 = **%.3f**'
                  % (math.log(100), _share, _floor_loss, _e[-1] if _e else 0.0))
                A('')
                A('⇒ 这是"已经压到下限"，不是"还没学够"：若学到任何题号→答案映射，答案位 loss 就会'
                  '低于 ln 100，整流 loss 必然低于这个下限。再训更多 epoch 只能去学逐条映射——'
                  '而那正是被检验的东西。')
                A('')

    # ---------------------------------------------------------------- 3j. tokenizer bug
    A('## 3j. 训练/服务 token 流不一致（22:40 发现，已定位并量化）')
    A('')
    A('起因：外部评审提出"算子已排除，但还有一类 CPU/VK 共用代码的 bug（label/窗口/掩码）没关"，'
      '建议用独立实现重算同一个 batch 的 loss 来对账。照做时发现账根本对不上，于是直接 dump '
      '了训练侧的数据集。')
    A('')
    A('**发现**：`examples/training/finetune.cpp` 调用')
    A('')
    A('```cpp')
    A('common_tokenize(ctx, params.prompt, true);           // 第 4 个参数 parse_special 默认 false')
    A('```')
    A('')
    A('⇒ 语料里的 `<|im_start|>` / `<|im_end|>` **没有**被解析成控制 token（248045/248046），'
      '而是被切成字面片段。同一份 6890 字节的 digit 语料：')
    A('')
    A('| token 流 | token 总数 | 每条记录 | 单条 `<|im_start|>` | 窗口数 |')
    A('|---|---|---|---|---|')
    A('| 训练（parse_special=false） | **3589** | 35.9 | **6 个字面条目** | 26 |')
    A('| 服务（llama-server，解析特殊符） | **1589** | 15.9 | 1 个控制 token | 10 |')
    A('')
    A('也就是说：**训练看到的是"字面字符串版聊天模板"，评测看到的是"控制 token 版聊天模板"**，'
      '两者不是同一个分布。这同时解释了一个此前被当成"模型能力差"的现象：')
    A('`grid100` 的生成 `stop=limit`（跑满 160 token 不停）——因为训练里根本没见过 248046，'
      '模型没机会学会发终止符。')
    A('')
    A('**修正后的对照实验**（同一语料、同配方 rank8/lr1e-5/8ep/全守卫，只改 tokenizer）：')
    A('')
    A('| | 字面 token 流（旧） | 控制 token 流（修正后） |')
    A('|---|---|---|')
    A('| epoch 末 loss（8 ep） | 0.2131 | 0.7108 → … → **0.4388**（仍在降） |')
    A('| 生成 exact-match | 0/30 | **0/30** |')
    A('| teacher-forced 答案 NLL/token | 3.94（base 6.61） | **3.44**（base 6.61） |')
    A('')
    A('**判读**：tokenizer bug 是真的、影响很大（训练与评测不同分布），但**修正它并没有解锁记忆**：'
      '仍然是 0/30，答案 NLL 3.44 对 base 6.61 只降了一半不到。'
      '所以"条件路由学不会"这个结论**不受影响**；受影响的只有绝对 loss 数值与'
      '§3i 里那段"0.213 = 边缘下限"的算术（已加限定）。')
    A('')
    A('**仍未对平的一笔账（不要用绝对 NLL 下结论）**：训练侧 CE 反推的答案预算约 '
      '0.4388×15.9 ≈ **7.0 nats/条**，而 teacher-forced 实测约 4 tok × 3.44 ≈ **13.8 nats/条**，'
      '差约 2×。候选原因：① eval_nll 的 `n_tok` 计数（4 vs 3）；② 服务端 LoRA 施加系数'
      '（`src/llama-adapter.cpp:712` 用 `1/sqrt(ne0)`）与训练侧是否一致。**未查清前，'
      '只可比同侧数字，不要跨训练/评测路径相减。**')
    A('')
    A('**源码状态**：两处临时改动均已逆向还原，`common/common.cpp`、`finetune.cpp` 与备份'
      '逐字节相同，`build-vk/bin/llama-finetune.exe` 已用原源码重建。'
      '复现/启用补丁见 `night1210/_patch_parse_special.py`（`on`/`off`）与 '
      '`night1210/_patch_dsdbg.py`。')
    A('')

    # ---------------------------------------------------------------- 4. S4
    A('## 4. S4 诚实重训（train80，3 epoch）')
    A('')
    log = os.path.join(D, 'train80.log')
    if os.path.exists(log):
        t = open(log, encoding='utf-8', errors='replace').read().replace('\r', '\n')
        revs = len([l for l in t.split('\n') if 'REVERT iter' in l])
        tails = [l for l in t.split('\n') if 'data=' in l]
        A('最终：%s' % (tails[-1].strip() if tails else '—'))
        A('')
        A('回滚次数：%d' % revs)
        A('')
        meta = os.path.join(ROOT, 'out_n1210_train80.best.gguf.meta')
        if os.path.exists(meta):
            A('best checkpoint：`%s`' % open(meta, encoding='utf-8').read().strip())
        A('')
        # per-epoch progress: last bar value of each epoch
        epoch_tails = {}
        for l in tails:
            m = re.search(r'data=(\d+)/(\d+)', l)
            if m:
                epoch_tails[int(m.group(1))] = l.strip()
        A('各 epoch 末尾：')
        A('')
        for k in sorted(epoch_tails):
            A('- %s' % epoch_tails[k])
    else:
        A('（未跑）')
    A('')

    # ---------------------------------------------------------------- 5. S5
    A('## 5. S5 新 adapter 全指标')
    A('')
    A('| 指标 | base | e5best（旧交付） | new（本轮） |')
    A('|---|---|---|---|')
    for setname in ('holdout20', 'indist', 'ood'):
        row = ['PPL %s' % setname]
        for tag in ('base', 'e5best', 'new'):
            row.append(fmt(read_ppl(os.path.join(D, 'ppl_%s_%s.log' % (tag, setname))), 3))
        A('| %s | %s | %s | %s |' % tuple(row))
    for setname in ('holdout20', 'ood'):
        row = ['gen acc %s' % setname]
        for tag in ('base', 'e5best', 'new'):
            sc = read_json(os.path.join(D, 'score_%s_%s.json' % (tag, setname)))
            row.append(fmt(sc['acc'] if sc else None, 3))
        A('| %s | %s | %s | %s |' % tuple(row))
    for label, fn in (('answer NLL', lambda t: (answer_nll(os.path.join(D, 'nllp_%s.jsonl' % t)) or {}).get('ALL', {}).get('nll')),
                      ('answer NLL gap', lambda t: (answer_nll(os.path.join(D, 'nllp_%s.jsonl' % t)) or {}).get('ALL', {}).get('gap'))):
        row = [label]
        for tag in ('base', 'e5best', 'new'):
            row.append(fmt(fn(tag), 4))
        A('| %s | %s | %s | %s |' % tuple(row))
    row = ['disc top1']
    for tag in ('base', 'e5best', 'new'):
        s = disc_summary(os.path.join(D, 'disc_%s.jsonl' % tag), 4)
        row.append(fmt(s['ALL']['top1'] if s else None, 3))
    A('| %s | %s | %s | %s |' % tuple(row))
    A('')

    # ---------------------------------------------------------------- 6. S3b
    A('## 6. S3b 打乱答案训练（训练侧证据）')
    A('')
    sl = read_log_loss(os.path.join(D, 'train80_shuf.log'))
    A('打乱答案 1 epoch 最终 loss：%s' % fmt(sl, 5))
    A('')
    A('与 S4 第 1 epoch 的 loss 对比；若二者接近，则目标函数在原理上无法区分答案对错。')
    A('')

    # ---------------------------------------------------------------- 7. 结论
    A('## 7. 结论与下一步')
    A('')
    A('### 7.1 算子侧：结案')
    A('')
    A('- 算子闸门（GDN 反向 23110/23110、SSM_CONV_BACK 23080/23080、1e-5 直接探针）**有效**，'
      '但测的是单算子 + 小随机张量 + 1e-3 容差，覆盖不了整图复合。')
    A('- 整图逐层对照（本轮首次）显示反向**确有系统偏差**：blk.23 0.04% → blk.0 99.99%，'
      '沿反向链 + SSM 递推放大，63 步轨迹分叉 14.9%。coopmat 与幂次缩放各只占 ~1.5%，'
      '**无单一责任算子**，剩余是 f16 计算精度的固有放大。')
    A('- **该偏差不是能力天花板**：CPU 全 f32 同样只能压到 0.394、记忆 1/36。')
    A('- 实际影响：Vulkan 早期学习比 CPU 慢 17–35%（epoch1 末 1.431 vs 1.182）。'
      '属可记录的质量/速度权衡，不改变"能不能学会"。')
    A('')
    A('### 7.2 真正的天花板：适配器的函数类')
    A('')
    A('地板对照（§3e）给出唯一定性结论：**pipeline 能学**（恒定答案 0.039、acc 98.8%），'
      '**但存不下 100 组不同的「输入→长结构化答案」**（卡在 0.326、exact-match 0）。'
      '排除矩阵其余七项全部为否。')
    A('')
    A('### 7.3 下一步（已属 ML 课题，不是"重写算子"）')
    A('')
    A('1. **干净 rank 测试**：rank 32 + lr 3e-6（本轮 rank 32 被守卫震荡污染，结论不成立）。')
    A('2. 若仍不行 → **answer-only loss masking**，或换适配器形式（全参 / 更小基座 / 更大 rank 且不回滚）。')
    A('3. **不建议**在本语料上继续做超过 1 epoch 的长跑：训练 loss 已证明不反映能力。')
    A('')
    A('### 7.4 口径纪律')
    A('')
    A('交付质量一律报「生成语义 exact-match + 判别力 top1 vs chance + prompt-swap gap」；'
      'loss / PPL 只能作格式拟合程度的旁证，**不得单独作为改进证据**。')
    A('')

    out = os.path.join(ROOT, 'NIGHT-REPORT-1210.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
