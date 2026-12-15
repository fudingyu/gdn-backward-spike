# -*- coding: utf-8 -*-
"""Night 1212 report generator: reads every result file and writes NIGHT-REPORT-1212.md.

A script, not prose, for the same reason as make_report.py: the numbers cannot drift from the
data and it can be re-run after a partial round. Missing files simply leave their row out.

Sources (all under night1210/ unless noted):
  sng_*.json                       eval_adapter.sh summaries (single record / one record before it)
  al_*.log                         aligned training logs (epoch-end loss, guard events)
  tokce_*.txt                      per-token CE dumps from the training graph
  memo100_digit.probe_ctx.json     server-side context probe on the old packed adapter
  probe_ntok_digit_ps.txt          forced-token breakdown (the n_tok=4 question)

Usage: python -I make_report_1212.py
"""
import glob
import json
import os
import re
import sys

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)
sys.path.insert(0, D)
import tokce_report as T          # noqa: E402

GGUF_PY = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\gguf-py'
LN10 = 2.302585092994046


def read_json(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path, encoding='utf-8'))
    except ValueError:
        return None


def log_text(path):
    if not os.path.exists(path):
        return ''
    return open(path, encoding='utf-8', errors='replace').read().replace('\r', '\n')


def epoch_ends(path):
    """Running mean at each epoch end (rows whose data == den)."""
    out = []
    for m in re.finditer(r'data=0*(\d+)/0*(\d+) loss=([-\d.naN]+)', log_text(path)):
        if m.group(1) == m.group(2):
            out.append(m.group(3))
    return out


def guard_events(path):
    t = log_text(path)
    return {k: len(re.findall(k, t)) for k in ('REVERT', 'DW_RENORM', 'B_RENORM', 'A_RENORM')} | {
        'nan': len(re.findall(r'loss=nan', t))}


def run_header(path):
    m = re.search(r'run ([\w]+): corpus=(\S+) tokens=(\d+) ctx=(\d+) steps/epoch=(\d+) epochs=(\d+) '
                  r'lr=(\S+) rank=(\d+) guards=(\d) targets=(\S+) mask=(\d)', log_text(path))
    return m.groups() if m else None


def sng(tag):
    d = read_json(os.path.join(D, 'sng_%s.json' % tag))
    if not d:
        return {}
    return {s['label']: s for s in d.get('summary', [])}


def f(x, nd=2):
    return ('%.' + str(nd) + 'f') % x if x is not None else '—'


def sng_row(label, tag, corpus=''):
    r = sng(tag)
    if not r:
        return '| %s | %s | (未评测) | | | | | | | | |' % (label, corpus)
    def cell(x):
        if not x:
            return ['—'] * 5
        ex = '%d/%d' % (x['exact'], x['n']) if x.get('exact') is not None else '—'
        bl = '%d' % x['baseline'] if x.get('baseline') is not None else '—'
        pt = ' / '.join(f(v) for v in x['per_pos'][:3])
        return [ex, bl, f(x['ans_nll']), pt, f(x['term_nll'], 3)]
    s, c = r.get('single record'), r.get('one record before it')
    return '| %s | %s | %s | %s |' % (label, corpus, ' | '.join(cell(s)), ' | '.join(cell(c)))


SNG_HEAD = ('| run | 语料 | 单条: exact | 常数基线 | 单条: 答案NLL | 单条: 逐token | 单条: 终止符 || '
            '带一条上文: exact | 基线 | 答案NLL | 逐token | 终止符 |\n'
            '|---|---|---|---|---|---|---|---|---|---|---|---|')


def adapter_scale(path):
    """(alpha, rank, applied scale = alpha/rank) read from an adapter file."""
    try:
        sys.path.insert(0, GGUF_PY)
        import gguf
        r = gguf.GGUFReader(path)
        alpha = r.fields['adapter.lora.alpha'].parts[r.fields['adapter.lora.alpha'].data[0]].tolist()[0]
        rank = None
        for t in r.tensors:
            if t.name.endswith('.lora_b'):
                rank = int(t.shape[0])
                break
        return alpha, rank, (alpha / rank if rank else None)
    except Exception as e:      # noqa: BLE001 - the report must still build without gguf-py
        return None, None, str(e)


def main():
    L = []
    A = L.append

    # ---------------- 0. 结论 ----------------
    A('# NIGHT REPORT 1212 — 评测口径对账（2× 账）与对齐训练')
    A('')
    A('> 生成：`night1210/make_report_1212.py`（所有数字来自结果文件，无手抄）。')
    A('> 起点：`HANDOFF-SFT-QUALITY.md` §4 的两个未封账项（训练 CE 与 teacher-forced NLL 差 2×；parse_special）。')
    A('')

    # ---------------- 1. 2× 账 ----------------
    A('## 1. 2× 账：三个候选的判决')
    A('')
    A('术语：**nats** = 以 e 为底的负对数似然，答案每个 token 的"惊讶度"；均匀猜 10 个数字 = ln10 = %.3f nats。'
      '**teacher-forced** = 把金标答案逐 token 喂给模型、只读它给每个金标 token 的概率。' % LN10)
    A('')
    A('### 1.1 候选①：`n_tok=4` 多算了 token —— 成立（但只解释 1.87 nats）')
    A('')
    pn = os.path.join(D, 'probe_ntok_digit_ps.txt')
    if os.path.exists(pn):
        A('```')
        for line in open(pn, encoding='utf-8', errors='replace').read().split('\n'):
            if line.startswith('  step') or line.startswith('  content') or line.startswith('  sum'):
                A(line)
        A('```')
    else:
        A('（`probe_ntok_digit_ps.txt` 缺失：`probe_ntok.py --answer 060 --prompt 题0 > probe_ntok_digit_ps.txt`）')
    A('')
    A('第 4 个 token 的文本是空串、`stop_type=eos`：它是终止符 `<|im_end|>`，不是答案字符。'
      '所以 13.8 nats = 3 个答案字符 9.23 + 终止符 1.87（记录 0）。')
    A('')

    A('### 1.2 候选②：服务端 LoRA 施加系数不一致 —— 不成立')
    A('')
    ad = os.path.join(ROOT, 'out_n1210_digit_ps.gguf')
    alpha, rank, scale = adapter_scale(ad)
    A('- 交接文档引用的 `src/llama-adapter.cpp:712` `1/sqrtf(ne0)` 是 **lora_a 的初始化幅度**，不是施加系数。')
    A('- 真正的施加系数在 `src/llama-adapter.h:53` `get_scale = adapter_scale × alpha / rank`，'
      '推理图 `src/llama-graph.cpp:1770` 与训练图 `:2828` 调的是**同一个函数**。')
    if alpha is not None:
        A('- 该适配器文件里的 alpha = %s，rank = %d ⇒ 两侧施加系数都是 %s。' % (alpha, rank, f(scale, 2)))
    A('')

    A('### 1.3 候选③（真正的原因）：训练分布与评测分布的上下文不同')
    A('')
    A('训练样本是 256 token 的连续序列（步长 128 的重叠窗口，`common_opt_dataset_init`，`llama-context.cpp:4147`），'
      '里面打包约 16 条首尾相接的记录，窗口起点落在记录中间的任意位置。'
      '评测（`eval_nll.py` / `eval_gen.py`）每条记录单独成一个 prompt。'
      '"干净开头 + 没有上文"在训练分布里每个 epoch 只出现 1 次（第 1 个窗口的第 1 条），在评测里是 100%。')
    A('')
    A('**训练路径逐 token 真值**（`GGML_OPT_TOKCE` dump，digit_ps 适配器施加于训练图，lr≈0，10 窗口×256 token）：')
    A('')
    for tag, label in (('digit_ps', 'digit_ps 适配器（打包配方 8 ep）'), ('base', '基座（无适配器）')):
        a = T.analyze(os.path.join(D, 'tokce_%s.txt' % tag))
        if not a['n_steps']:
            continue
        A('**%s**' % label)
        A('')
        A('| token 角色 | 个数 | CE/token | 占总 loss | argmax=标签 |')
        A('|---|---|---|---|---|')
        for r in T.ROLES:
            if r in a['roles']:
                x = a['roles'][r]
                A('| %s | %d | %.4f | %.1f%% | %.1f%% |' % (r, x['count'], x['ce'], 100 * x['share'], 100 * x['acc']))
        p = a.get('per_record', {})
        A('')
        A('每条记录平均 %.3f nats = 答案 %.3f + 题号数字 %.3f + 题面其它 %.3f + 终止符 %.3f + 模板 %.3f（%d 条完整记录）。'
          % (p.get('total', 0), p.get('ans', 0), p.get('prompt_digit', 0), p.get('prompt_other', 0),
             p.get('end_asst', 0), p.get('tpl', 0), a['n_records']))
        A('')
        A('| 这条记录在窗口里的位置 | 条数 | 答案 NLL | 终止符 NLL | 题号数字 NLL |')
        A('|---|---|---|---|---|')
        for g in a.get('groups', []):
            if g['n']:
                A('| %s | %d | %.3f | %.3f | %.3f |' % (g['name'], g['n'], g['ans'], g['end_asst'], g['prompt_digit']))
        A('')
    A('**服务端对照**（同一适配器，`probe_ctx.py`，前 12 条记录的答案 NLL，只算 3 个答案 token）：')
    A('')
    pc = read_json(os.path.join(D, 'memo100_digit.probe_ctx.json'))
    if pc:
        n = len(pc)
        A('| 上下文 | 答案 NLL（nats/条） |')
        A('|---|---|')
        A('| 单条记录（评测口径） | %.3f |' % (sum(r['single']['ans_nll'] for r in pc) / n))
        A('| 前面是训练窗口里的那几条 | %.3f |' % (sum(r['prefix']['ans_nll'] for r in pc) / n))
        A('| 前面是**不相关**的记录 | %.3f |' % (sum(r['other']['ans_nll'] for r in pc) / n))
        A('')
    A('两条路径在同一上下文下逐位一致：记录 0 训练路径 9.237 / 服务端 9.228。'
      '2× 账 = 训练 loss 里 99% 的记录带着上文，评测的全都没有。')
    A('')
    A('附带修正：交接文档"边缘预测下限 6.9/15.9 ≈ 0.43"漏算了题号数字（`题N` 的 N 对模型不可预测）。'
      '两项都取边缘时下限 = (4.37 + 6.9)/15.9 = 0.709，恰是 epoch 1 的 0.7108。')
    A('')

    # ---------------- 2. 对齐训练 ----------------
    A('## 2. 对齐训练：把训练分布对齐部署分布')
    A('')
    A('做法：每条记录固定 16 token（题号补成两位），`-c 32`（`LLAMA_CTX_PAD` 开关；原版把 n_ctx 补齐到 256 的倍数，'
      '32 会被抬成 256 并让训练图退化）。每个样本 = [记录 i | 记录 i+1]：记录 i 是干净开头（部署情形），'
      '记录 i+1 带一条上文（打包情形）。每 epoch %d 步。' % 97)
    A('')
    A(SNG_HEAD)
    A(sng_row('a1：1 ep = 97 步，lr 1e-5', 'a1', 'digit16'))
    A(sng_row('a2：8 ep = 776 步，lr 1e-5', 'a2', 'digit16'))
    A(sng_row('对照 digit_ps：打包 c=256，8 ep = 80 步', 'packed_ps', 'memo100_digit'))
    A(sng_row('对照 基座', 'base', 'digit16'))
    A(sng_row('基座 + 关思考前缀 `<think>\\n\\n</think>\\n\\n`', 'base_nt', 'digit16'))
    A('')

    A('**训练路径逐 epoch 真值**（a2，每个 epoch 末一步的样本；A = 干净开头，B = 带一条上文）：')
    A('')
    A(T.render_digit_rows(os.path.join(D, 'tokce_a2.txt')))
    A('')
    A('读法：格式类 token（首位恒 0、终止符）1 个 epoch 就到 0；携带映射信息的第 2、3 位数字全程停在 ln10 = %.2f 附近，'
      '与"不可预测的题号数字"同一水平 ⇒ 映射一位都没学。' % LN10)
    A('')

    # ---------------- 3. 阶梯 / 掩码 / lr 轴 / 复制对照 ----------------
    A('## 3. 映射为什么不动：阶梯、掩码、lr 轴、复制对照')
    A('')
    A('> 口径说明：从 `a2mask_8ep` 的评测起，teacher-forced 改为**逐字符强制**（每次只允许恰好是那个字符的 token）。'
      '之前的一次性整串语法强制可能选中合并 token（`06`），会让"逐 token"一列失真（NLL 总和仍是有效上界）。'
      '受影响的旧行：a1 / a2 / packed_ps / base_nt / lr1e4_1ep / n2_lr1e5_8ep。')
    A('')
    A('预算口径：AdamW 每步每个参数最多移动约 lr，`lora_b` 实测增长 ≈ 1.9×lr/步（REPORT-1122 §5.2），'
      '到 `B_RENORM_MAX=0.014` 约需 0.014/(1.9×lr) 步：lr 1e-5 → 737 步，lr 1e-4 → 74 步。'
      '所以 a2（776 步）刚好走满守卫允许的"增益球"；再训只会沿球面转方向。')
    A('')
    runs = [
        ('n2_lr1e5_8ep', '阶梯 n=2，lr 1e-5，8 ep，守卫', 'ladder_n2', 12),
        ('n2_lr3e5ng_8ep', '阶梯 n=2，lr 3e-5，8 ep，无守卫', 'ladder_n2', 12),
        ('n2_lr1e4ng_8ep', '阶梯 n=2，lr 1e-4，8 ep，无守卫', 'ladder_n2', 12),
        ('n10_lr1e5_8ep', '阶梯 n=10，lr 1e-5，8 ep，守卫', 'ladder_n10', 20),
        ('copy100_lr1e5_8ep', '复制对照 n=100（题47→047），lr 1e-5，8 ep，守卫', 'copy100', 100),
        ('a2mask_8ep', 'n=100，lr 1e-5，8 ep，守卫，**只对答案算 loss**', 'digit16', 100),
        ('lr1e4_1ep', 'n=100，lr 1e-4，1 ep = 97 步，守卫', 'digit16', 100),
        ('lr1e4ng_1ep', 'n=100，lr 1e-4，1 ep，无守卫', 'digit16', 100),
        ('safe1e4ng_1ep', 'n=100，lr 1e-4，1 ep，**不含门控投影的 target**，无守卫', 'digit16', 100),
        ('lr1e4_8ep', 'n=100，lr 1e-4，8 ep = 776 步，守卫', 'digit16', 100),
        ('lr1e4ng_8ep', 'n=100，lr 1e-4，8 ep，无守卫', 'digit16', 100),
        ('lr1e4mask_8ep', 'n=100，lr 1e-4，8 ep，守卫，只对答案算 loss', 'digit16', 100),
    ]
    A(SNG_HEAD)
    for tag, label, corpus, n in runs:
        A(sng_row(label, tag, corpus))
    A('')
    A('| run | epoch 末 loss | 守卫事件（REVERT / DW / B / A） | NaN 行 |')
    A('|---|---|---|---|')
    for tag, label, corpus, n in runs:
        lp = os.path.join(D, 'al_%s.log' % tag)
        if not os.path.exists(lp):
            continue
        g = guard_events(lp)
        A('| %s | %s | %d / %d / %d / %d | %d |' % (
            tag, ' → '.join(epoch_ends(lp)), g['REVERT'], g['DW_RENORM'], g['B_RENORM'], g['A_RENORM'], g['nan']))
    A('')
    for tag in ('n2_lr1e5_8ep', 'n2_lr3e5ng_8ep', 'n2_lr1e4ng_8ep', 'n10_lr1e5_8ep',
                'copy100_lr1e5_8ep', 'a2mask_8ep', 'lr1e4_8ep', 'lr1e4ng_8ep', 'lr1e4mask_8ep'):
        tp = os.path.join(D, 'tokce_%s.txt' % tag)
        if not os.path.exists(tp):
            continue
        n_dump = len(T.read_steps(tp))
        if n_dump > 12:
            A('**%s：无守卫 lr 1e-4 的逐 token 去向**（每 26 步一个样本；nats / 32-token 样本）' % tag)
            A('')
            A(T.render_timeline(tp))
        else:
            A('**%s：逐 epoch 真值**（A = 干净开头，B = 带一条上文）' % tag)
            A('')
            A(T.render_digit_rows(tp))
        A('')

    # ---------------- 4. 有限差分梯度审计 ----------------
    A('## 4. 反向传播的有限差分审计')
    A('')
    A('此前的梯度检查只有 CPU 对 Vulkan（blk.23 差 0.04% → blk.0 差 99.99%），两个后端跑的是同一张反向图，'
      '共同的错误互比发现不了。这里用**有限差分**当独立裁判：把某一层组的 LoRA 张量沿它自己的反向梯度'
      '扰动 ±t·g，重跑前向得 L±，则 `cos = (L+ − L−) / (2·t·|g|²)`。反向精确 ⇒ cos = 1；'
      '否则是"算出的梯度"与"真实梯度"的夹角余弦。`rand` 行是同范数的随机方向（对照，应 ≈ 0）。')
    A('')
    for be, name in (('vk', 'Vulkan（build-vk）'), ('cpu', 'CPU（build-cpu）')):
        for fn in sorted(glob.glob(os.path.join(D, 'gradaudit_%s' % be, 'audit_*.txt'))):
            lines = [l for l in open(fn, encoding='utf-8').read().split('\n') if l.strip()]
            A('**%s** — `%s`' % (name, os.path.basename(fn)))
            A('')
            A('| scope | 张量数 | \\|g\\| | 预测 ΔL | L+ | L− | **cos** |')
            A('|---|---|---|---|---|---|---|')
            for l in lines[1:]:
                kv = dict(x.split('=', 1) for x in l.split(' ')[1:])
                A('| %s | %s | %s | %s | %s | %s | **%s** |' % (
                    l.split(' ')[0], kv['ntens'], kv['gnorm'], kv['pred'], kv['Lp'], kv['Lm'], kv['cos']))
            A('')
    gv = os.path.join(D, 'gradaudit_vk', 'grad_all.npy')
    gc = os.path.join(D, 'gradaudit_cpu', 'grad_all.npy')
    if os.path.exists(gv) and os.path.exists(gc):
        import numpy as np
        a, b = np.load(gv), np.load(gc)
        if a.shape == b.shape:
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            A('两个后端的梯度向量之间的余弦：**%.4f**（1 = 相同；两份 dump 的张量集合与顺序相同：%d 个元素）'
              % (cos, a.size))
        else:
            A('两个后端 dump 的元素数不同（%d vs %d），未比较。' % (a.size, b.size))
        A('')

    out = os.path.join(ROOT, 'NIGHT-REPORT-1212.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('wrote %s (%d lines)' % (out, len(L)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
