# -*- coding: utf-8 -*-
"""P-FFT (0.8B: full finetune vs LoRA) + S1-PROG (10M from scratch: attention vs GDN-like).

Self-contained: reads the corpora from this directory, imports no harp-llm code.

Arms
  P-LORA-ans    Qwen3.5-0.8B + LoRA r16 a32, prog1000 answer-only
  P-FFT-ans     Qwen3.5-0.8B full finetune,   prog1000 answer-only
  P-FFT-trace   Qwen3.5-0.8B full finetune,   prog1000 trace answers
  S1-{attn,gdn,gdn_neg}-{ans,trace}[-10k]    10M from-scratch model

Reported for every arm (written to <out>/<arm>.json): train100 / unseen exact, the unseen
copy-init (46) and real-compute (54) splits, and for trace targets full_trace_exact,
final_value_exact and per-step snapshot accuracy.

Common recipe: loss only on the answer + <|im_end|> (MASK=1), AdamW(wd=0.01), 5% warmup +
cosine to 0.1 x lr, grad clip 1.0, seed 20261113, no revert / renorm guards, greedy decoding.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261113
HF = '/root/harpll_cot_env/model/Qwen3.5-0.8B-hf'
U = '<|im_start|>user\n'
A = '<|im_end|>\n<|im_start|>assistant\n'
REC_RE = re.compile(r'<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n(.*?)<\|im_end\|>\n', re.S)
PROG_RE = re.compile(r'^程序变量初始值：(.*?)。执行：(.*?)。请给出程序执行结束后 (x\d) 的值（整数）。$')
VAL_RE = re.compile(r'\{"value":\s*(-?\d+)\}')
SNAP_RE = re.compile(r'\[[^\]]*\]')
# Ablations of the 97/100 -> 29/100 gap between P-LORA-ans (bs16 lr1e-4 r16) and local run 30a
# (bs1 lr2e-5 r8, Vulkan, guards). A2 is the 1:1 twin of 30a apart from the guards / backend.
ABL = {
    'A1-bs16-lr2e5-r8': dict(bs=16, lr=2e-5, r=8),
    'A2-bs1-lr2e5-r8':  dict(bs=1, lr=2e-5, r=8),
}
LORA_TARGETS = ("in_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                "down_proj", "in_proj_qkv", "in_proj_z")


def log(msg):
    sys.stdout.write('[%s] %s\n' % (time.strftime('%H:%M:%S'), msg))
    sys.stdout.flush()


# ----------------------------------------------------------------------------- data
def read_corpus(name, n_keep=None):
    """Strip the 3 tail dummies and the padding; return [(prompt, answer)]."""
    raw = open(os.path.join(HERE, name), encoding='utf-8').read()
    recs = [(p, a.rstrip('的')) for p, a in REC_RE.findall(raw)]
    if n_keep is not None:
        assert len(recs) == n_keep + 3, (name, len(recs))
        recs = recs[:n_keep]
    return recs


def parse_prog(prompt):
    m = PROG_RE.match(prompt)
    assert m, prompt
    init = {k: int(v) for k, v in re.findall(r'(x\d) = (-?\d+)', m.group(1))}
    return init, m.group(2).split('；'), m.group(3)


def vkey(v):
    return int(v[1:])


def run_prog(prompt):
    """Execute the register program: (init[query], snapshot after each statement, final[query])."""
    init, stmts, query = parse_prog(prompt)
    names = sorted(init, key=vkey)
    st = dict(init)
    snaps = []
    for s in stmts:
        m = re.match(r'^(x\d):=(x\d)$', s)
        if m:
            st[m.group(1)] = st[m.group(2)]
        else:
            m = re.match(r'^(x\d):=(x\d)([+-])(\d+)$', s)
            assert m, s
            v = st[m.group(2)]
            st[m.group(1)] = v + int(m.group(4)) if m.group(3) == '+' else v - int(m.group(4))
        snaps.append([st[v] for v in names])
    return init[query], snaps, st[query]


def gold_trace(prompt):
    _, snaps, final = run_prog(prompt)
    return ' '.join('[' + ','.join(str(x) for x in sn) + ']' for sn in snaps) + ' ; {"value": %d}' % final


def fmt_prog(init, stmts, query):
    names = sorted(init, key=vkey)
    return '程序变量初始值：%s。执行：%s。请给出程序执行结束后 %s 的值（整数）。' % (
        '，'.join('%s = %d' % (k, init[k]) for k in names), '；'.join(stmts), query)


def gen_prog_sl(rng):
    """Same distribution as night1210/make_prog1000.py::gen_prog_straight_line."""
    nv = rng.choice([2, 3, 3])
    names = ['x%d' % i for i in range(nv)]
    init = {v: rng.randint(-6, 9) for v in names}
    stmts = []
    for _ in range(rng.randint(2, 4)):
        if rng.random() < 0.5:
            stmts.append('%s:=%s' % (rng.choice(names), rng.choice(names)))
        else:
            t = rng.choice(names)
            stmts.append('%s:=%s%s%d' % (t, t, rng.choice('+-'), rng.randint(0, 7)))
    return init, stmts, rng.choice(names)


def final_value(text):
    m = VAL_RE.search(text or '')
    return int(m.group(1)) if m else None


def score(recs, gens, is_trace):
    out = dict(n=len(recs), exact=0, copy_n=0, copy_ok=0, real_n=0, real_ok=0, out_is_init=0)
    if is_trace:
        out.update(full=0, final=0, snap_ok=[0] * 4, snap_tot=[0] * 4)
    for (p, gold), g in zip(recs, gens):
        g = (g or '').strip()
        init_q, _, final = run_prog(p)
        gv = final_value(g)
        ok = (gv == final)
        out['out_is_init'] += int(gv == init_q)
        out['exact'] += int(g == gold.strip())
        if init_q == final:
            out['copy_n'] += 1
            out['copy_ok'] += int(ok)
        else:
            out['real_n'] += 1
            out['real_ok'] += int(ok)
        if is_trace:
            out['full'] += int(g == gold.strip())
            out['final'] += int(ok)
            gs, ms = SNAP_RE.findall(gold), SNAP_RE.findall(g.split(';')[0])
            for i, (x, y) in enumerate(zip(gs, ms)):
                if i < 4:
                    out['snap_tot'][i] += 1
                    out['snap_ok'][i] += int(x == y)
    return out


def show(s):
    txt = 'exact %d/%d | copy-init %d/%d | real %d/%d' % (
        s['exact'], s['n'], s['copy_ok'], s['copy_n'], s['real_ok'], s['real_n'])
    if 'full' in s:
        txt += ' | full_trace %d | final_value %d | snap %s' % (
            s['full'], s['final'], ' '.join('%d/%d' % (a, b) for a, b in zip(s['snap_ok'], s['snap_tot'])))
    return txt


# ----------------------------------------------------------------------------- training helpers
def lr_schedule(opt, total, lr, warm_frac=0.05, min_frac=0.1):
    warm = max(1, int(total * warm_frac))

    def f(step):
        if step <= warm:
            mult = step / warm
        else:
            p = (step - warm) / max(1, total - warm)
            mult = min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g['lr'] = lr * mult
    return f


def pad_batch(rows, pad_id):
    t = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), t), pad_id, dtype=torch.long)
    att = torch.zeros((len(rows), t), dtype=torch.long)
    lab = torch.full((len(rows), t), -100, dtype=torch.long)
    for i, (seq, sup_from) in enumerate(rows):
        n = len(seq)
        ids[i, :n] = torch.tensor(seq)
        att[i, :n] = 1
        lab[i, sup_from:n - 1] = ids[i, sup_from + 1:n]
    return ids, att, lab


def fit(model, rows, epochs, lr, bs, pad_id, device, big, tag):
    """rows = [(token ids, first supervised position)]. Returns per-epoch mean answer NLL."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    spe = math.ceil(len(rows) / bs)
    sched = lr_schedule(opt, epochs * spe, lr)
    rng = random.Random(SEED)
    hist, step = [], 0
    for ep in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        tot = cnt = 0.0
        for bi in range(spe):
            ids, att, lab = pad_batch([rows[i] for i in order[bi * bs:(bi + 1) * bs]], pad_id)
            ids, att, lab = ids.to(device), att.to(device), lab.to(device)
            sel = (lab[:, :-1] != -100).reshape(-1)
            if big:
                # logits only where there is a label: avoids materialising [B, T, 248k] in fp32
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
                    hs = h[:, :-1].reshape(-1, h.size(-1))[sel]
                    lg = model.lm_head(hs)
                loss = F.cross_entropy(lg.float(), lab[:, :-1].reshape(-1)[sel])
            else:
                out = model(input_ids=ids, attention_mask=att)
                logits = out.logits if hasattr(out, 'logits') else out
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                       lab[:, :-1].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            step += 1
            sched(step)
            opt.step()
            k = int((lab[:, :-1] != -100).sum())
            tot += float(loss.item()) * k
            cnt += k
        hist.append(tot / max(cnt, 1))
        log('%s ep %d/%d answer NLL %.5f' % (tag, ep + 1, epochs, hist[-1]))
    return hist


# ----------------------------------------------------------------------------- 0.8B arms
class LoraLine(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.scale * (x.float() @ self.a.T @ self.b.T).to(x.dtype)


def rows_08b(tok, recs, im_end):
    """Tokenize prompt and answer as one stream; supervise from the last prompt token on."""
    rows, boundary = [], 0
    for p, a in recs:
        pre = tok(U + p + A, add_special_tokens=False)['input_ids']
        full = tok(U + p + A + a, add_special_tokens=False)['input_ids'] + [im_end]
        n = 0
        while n < len(pre) and n < len(full) and pre[n] == full[n]:
            n += 1
        boundary += int(n != len(pre))
        rows.append((full, n - 1))
    log('prompt prefix is not a token-prefix of the full record on %d/%d records' % (boundary, len(recs)))
    return rows


@torch.no_grad()
def gen_08b(model, tok, recs, max_new, device, im_end, pad_id):
    """Greedy, one record at a time (no padding, so no cache / mask edge cases)."""
    outs = []
    for p, _ in recs:
        ids = torch.tensor([tok(U + p + A, add_special_tokens=False)['input_ids']], device=device)
        text = ''
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=max_new, do_sample=False,
                                   eos_token_id=im_end, pad_token_id=pad_id)
            text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=False)
        except Exception as e:  # generate not supported by this architecture: re-forward each step
            log('model.generate failed (%s: %s) -> manual greedy' % (type(e).__name__, str(e)[:120]))
            cur = ids
            for _ in range(max_new):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    nxt = int(model(input_ids=cur).logits[0, -1].argmax())
                if nxt == im_end:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
            text = tok.decode(cur[0, ids.shape[1]:], skip_special_tokens=False)
        outs.append(text.split('<|im_end|>')[0])
    return outs


def run_p_arm(arm, train, unseen, args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(HF)
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|endoftext|>')
    is_trace = arm.endswith('trace')
    max_new = 64 if is_trace else 24
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16)  # bf16 weights (fp32 masters OOM on 24 GB)
    n_lora = 0
    if arm.startswith('P-LORA'):
        r = ABL.get(arm, {}).get('r', args.lora_r)
        for p in model.parameters():
            p.requires_grad_(False)
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.Linear) and name.rsplit('.', 1)[-1] in LORA_TARGETS:
                setattr(model.get_submodule(name.rsplit('.', 1)[0]), name.rsplit('.', 1)[-1],
                        LoraLine(mod, r, 2.0 * r))
                n_lora += 1
        assert n_lora > 0, 'no LoRA target module matched'
    model.to(device)
    model.train()
    rows = rows_08b(tok, train, im_end)
    bs = args.bs if n_lora else args.fft_bs
    lr = args.lora_lr if n_lora else args.fft_lr
    bs, lr = ABL.get(arm, {}).get('bs', bs), ABL.get(arm, {}).get('lr', lr)
    res_bs = bs
    res = dict(arm=arm, seed=SEED, lora_modules=n_lora, lr=lr, epochs=0, batch_size=res_bs,
               params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               params_total=sum(p.numel() for p in model.parameters()), loss=[])
    log('%s: trainable %d / %d params, LoRA modules %d' % (arm, res['params_trainable'], res['params_total'], n_lora))
    tr100 = train[:100]

    def evaluate():
        model.eval()
        g_tr = gen_08b(model, tok, tr100, max_new, device, im_end, pad_id)
        g_un = gen_08b(model, tok, unseen, max_new, device, im_end, pad_id)
        model.train()
        return score(tr100, g_tr, is_trace), score(unseen, g_un, is_trace), g_un[:3]

    while True:
        res['loss'] += fit(model, rows, 10, lr, res_bs, pad_id, device, True, arm)
        res['epochs'] += 10
        model.eval()
        s_tr = score(tr100, gen_08b(model, tok, tr100, max_new, device, im_end, pad_id), is_trace)
        model.train()
        log('%s after %d ep: train100 %s' % (arm, res['epochs'], show(s_tr)))
        key = 'final' if is_trace else 'exact'
        if s_tr[key] >= 80 or res['epochs'] >= args.max_epochs:
            break
        res['extended'] = True
    res['train100'], res['unseen'], res['unseen_samples'] = evaluate()
    res['seconds'] = time.time() - t0
    log('%s DONE (%.0fs): train100 %s || unseen %s' % (arm, res['seconds'], show(res['train100']), show(res['unseen'])))
    del model
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- 10M arms
V_PAD, V_BOS, V_SEP, V_EOS = 0, 1, 2, 3
T_VAR, T_EQ, T_PLUS, T_MINUS, T_SEMI, T_Q, T_LB, T_RB, T_COMMA, T_INT0, VOCAB = 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 128


def tid(v):
    assert -48 <= v <= 48, v
    return T_INT0 + v + 48


def enc_prompt(init, stmts, query):
    ids, names = [V_BOS], sorted(init, key=vkey)
    for i, v in enumerate(names):
        ids += [T_VAR + int(v[1:]), T_EQ, tid(init[v])] + ([T_COMMA] if i < len(names) - 1 else [])
    for s in stmts:
        ids.append(T_SEMI)
        m = re.match(r'^(x\d):=(x\d)$', s)
        if m:
            ids += [T_VAR + int(m.group(1)[1:]), T_EQ, T_VAR + int(m.group(2)[1:])]
        else:
            m = re.match(r'^(x\d):=(x\d)([+-])(\d+)$', s)
            ids += [T_VAR + int(m.group(1)[1:]), T_EQ, T_VAR + int(m.group(2)[1:]),
                    T_PLUS if m.group(3) == '+' else T_MINUS, tid(int(m.group(4)))]
    return ids + [T_Q, T_VAR + int(query[1:]), V_SEP]


def enc_out(final, snaps=None):
    if snaps is None:
        return [tid(final), V_EOS]
    ids = []
    for sn in snaps:
        ids.append(T_LB)
        for j, x in enumerate(sn):
            ids += ([T_COMMA] if j else []) + [tid(x)]
        ids.append(T_RB)
    return ids + [T_SEMI, tid(final), V_EOS]


def rows_s1(recs, is_trace):
    rows = []
    for p, gold in recs:
        init, stmts, query = parse_prog(p)
        assert fmt_prog(init, stmts, query) == p
        init_q, snaps, final = run_prog(p)
        assert final == init_q or True
        assert gold == (gold_trace(p) if is_trace else '{"value": %d}' % final), (gold, p)
        pre = enc_prompt(init, stmts, query)
        rows.append((pre + enc_out(final, snaps if is_trace else None), len(pre) - 1))
    return rows


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w.float()).to(x.dtype)


def rope(x):
    d = x.shape[-1] // 2
    pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    fr = torch.outer(pos, inv)
    c, s = torch.cat([fr, fr], -1)[None, None], torch.cat([fr, fr], -1)[None, None]
    x1, x2 = x.float()[..., :d], x.float()[..., d:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, mask):
        b, t, d = x.shape
        r = lambda z: rope(z.view(b, t, self.h, d // self.h).transpose(1, 2))
        y = F.scaled_dot_product_attention(r(self.q(x)), r(self.k(x)), self.v(x).view(b, t, self.h, d // self.h).transpose(1, 2),
                                           attn_mask=mask).transpose(1, 2).reshape(b, t, d)
        return self.o(y)


class GDN(nn.Module):
    """Gated DeltaNet cell (simplified): L2-normalised q/k, input-dependent per-head decay,
    write gate beta, output gate. neg_beta: beta = 2*sigmoid(.) in (0, 2) instead of (0, 1)."""

    def __init__(self, d, h, neg_beta=False):
        super().__init__()
        self.h, self.neg_beta = h, neg_beta
        self.q, self.k, self.v, self.z = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.o = nn.Linear(d, d, bias=False)
        self.b = nn.Linear(d, h, bias=True)
        self.a = nn.Linear(d, h, bias=False)
        self.a_log = nn.Parameter(torch.zeros(h))
        self.dt_bias = nn.Parameter(torch.full((h,), -5.0))

    def forward(self, x, mask):
        b, t, d = x.shape
        h, dh = self.h, d // self.h
        n = lambda z: F.normalize(z.view(b, t, h, dh).float(), dim=-1)
        q, k = n(self.q(x)), n(self.k(x))
        v = self.v(x).view(b, t, h, dh).float()
        beta = torch.sigmoid(self.b(x).float())
        if self.neg_beta:
            beta = 2.0 * beta
        g = torch.exp(-F.softplus(self.a_log + self.dt_bias + self.a(x).float()))[:, :, :, None, None]
        st = x.new_zeros((b, h, dh, dh), dtype=torch.float32)
        key = (k * beta[:, :, :, None])[:, :, :, :, None]
        val = v[:, :, :, None, :]
        # left padding never occurs in training; padded tail positions never receive a label
        out = []
        for i in range(t):
            st = st * g[:, i] + key[:, i] * val[:, i]
            out.append((st * q[:, i, :, :, None]).sum(2))
        return self.o(torch.cat(out, dim=1).reshape(b, t, d).to(x.dtype) * F.silu(self.z(x).float()).to(x.dtype))


class Block(nn.Module):
    def __init__(self, kind, d, h, dff, neg_beta):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = GDN(d, h, neg_beta) if kind == 'g' else Attention(d, h)
        self.gate, self.up, self.down = nn.Linear(d, dff), nn.Linear(d, dff), nn.Linear(dff, d)

    def forward(self, x, mask):
        x = x + self.mix(self.n1(x), mask)
        return x + self.down(F.silu(self.gate(self.n2(x))) * self.up(self.n2(x)))


class SmallLM(nn.Module):
    def __init__(self, arch, d=384, h=6, dff=1024):
        super().__init__()
        kinds = ['a'] * 6 if arch == 'attn' else ['g', 'g', 'g', 'a', 'g', 'a']
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(512, d)   # absolute positions: the GDN blocks get no RoPE
        self.blocks = nn.ModuleList([Block(k, d, h, dff, arch == 'gdn_neg') for k in kinds])
        self.norm, self.head = RMSNorm(d), nn.Linear(d, VOCAB, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        x = self.emb(input_ids) + self.pos(torch.arange(input_ids.shape[1], device=input_ids.device))
        t = x.shape[1]
        causal = torch.ones((t, t), dtype=torch.bool, device=x.device).tril()
        pad = (attention_mask[:, None, :] == 0)[:, None] if attention_mask is not None else torch.zeros((x.shape[0], 1, 1, t), dtype=torch.bool, device=x.device)
        mask = causal[None, None] | pad
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))


@torch.no_grad()
def s1_eval(model, recs, is_trace, device):
    """Greedy decode; returns answer strings in the same format as the 0.8B arms."""
    max_new = 220 if is_trace else 6
    gens = []
    for p, _ in recs:
        init, stmts, query = parse_prog(p)
        pre = enc_prompt(init, stmts, query)
        cur = torch.tensor([pre], device=device)
        for _ in range(max_new):
            nxt = int(model(cur).argmax(-1)[0, -1])
            if nxt == V_EOS:
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
        ids = cur[0, len(pre):].tolist()
        if not is_trace:
            gens.append('{"value": %d}' % (ids[0] - T_INT0 - 48) if ids else '')
            continue
        snaps, cur_sn, tail = [], None, []
        for i in ids:
            if i == T_LB:
                cur_sn = []
            elif i == T_RB:
                if cur_sn is not None:
                    snaps.append(cur_sn)
                cur_sn = None
            elif i == T_SEMI:
                cur_sn = None
            elif i >= T_INT0:
                (cur_sn if cur_sn is not None else tail).append(i - T_INT0 - 48)
        txt = ' '.join('[' + ','.join(str(x) for x in sn) + ']' for sn in snaps)
        val = tail[-1] if tail else None
        gens.append((txt + ' ; ' if txt else '') + ('{"value": %d}' % val if val is not None else ''))
    return gens


def run_s1(arch, is_trace, train, unseen, args, device, tag, epochs):
    torch.manual_seed(SEED)
    t0 = time.time()
    model = SmallLM(arch).to(device)
    model.train()
    rows = rows_s1(train, is_trace)
    hist = fit(model, rows, epochs, 3e-4, 64, V_PAD, device, False, tag)
    model.eval()
    g_tr = s1_eval(model, train[:100], is_trace, device)
    g_un = s1_eval(model, unseen, is_trace, device)
    res = dict(arm=tag, seed=SEED, arch=arch, lr=3e-4, epochs=epochs, loss=hist,
               params_total=sum(p.numel() for p in model.parameters()),
               train100=score(train[:100], g_tr, is_trace), unseen=score(unseen, g_un, is_trace),
               unseen_samples=g_un[:3], seconds=time.time() - t0)
    log('%s DONE (%.0fs, %d params): train100 %s || unseen %s' % (
        tag, res['seconds'], res['params_total'], show(res['train100']), show(res['unseen'])))
    return res


def gen_more(existing, n, seed):
    rng, out, seen = random.Random(seed), [], set(existing)
    while len(out) < n:
        init, stmts, query = gen_prog_sl(rng)
        p = fmt_prog(init, stmts, query)
        if p in seen:
            continue
        seen.add(p)
        out.append((p, None))
    return [(p, gold_trace(p) if False else '{"value": %d}' % run_prog(p)[2]) for p, _ in out]


# ----------------------------------------------------------------------------- main
def selftest(device):
    tr_a, tr_t = read_corpus('prog1000_sl_al.txt', 1000), read_corpus('prog1000_sl_trace_al.txt', 1000)
    un_a, un_t = read_corpus('prog100_unseen_sl.txt'), read_corpus('prog100_unseen_sl_trace.txt')
    assert len(un_a) == len(un_t) == 100
    assert [p for p, _ in tr_a] == [p for p, _ in tr_t]
    assert not (set(p for p, _ in tr_a) & set(p for p, _ in un_a))
    lo = hi = 0
    for p, gold in tr_a + tr_t + un_a + un_t:
        init_q, snaps, final = run_prog(p)
        for x in [init_q, final] + [v for s in snaps for v in s]:
            lo, hi = min(lo, x), max(hi, x)
        assert gold == gold_trace(p) if gold.startswith('[') else gold == '{"value": %d}' % final, gold
    log('selftest data: train 1000 (+3 dummies stripped), unseen 100, disjoint, ints in [%d, %d]' % (lo, hi))
    assert -48 <= lo and hi <= 48
    rows_s1(tr_a[:200], False)
    rows_s1(tr_t[:200], True)
    for arch in ('attn', 'gdn', 'gdn_neg'):
        model = SmallLM(arch).to(device)
        rows = rows_s1(tr_t[:64], True)
        ids, att, lab = pad_batch(rows[:8], V_PAD)
        ids, att, lab = ids.to(device), att.to(device), lab.to(device)
        loss = F.cross_entropy(model(ids, att)[:, :-1].reshape(-1, VOCAB), lab[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        s1_eval(model, tr_a[:2], False, device)
        log('selftest %s: %d params, loss %.3f, grad finite %s' % (
            arch, sum(p.numel() for p in model.parameters()), float(loss.detach()),
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)))
    # 10k generator: distinct and disjoint from everything already in use
    more = gen_more([p for p, _ in tr_a + un_a], 2000, 7)
    assert len(set(p for p, _ in more)) == 2000 and not (set(p for p, _ in more) & set(p for p, _ in tr_a))
    log('selftest generator: 2000 extra programs, disjoint')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--arms', default='all')
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-lr', type=float, default=1e-4)
    ap.add_argument('--fft-lr', type=float, default=1e-5)
    ap.add_argument('--fft-bs', type=int, default=4, help='full-finetune arms: smaller batch (grad memory)')
    ap.add_argument('--max-epochs', type=int, default=20)
    ap.add_argument('--s1-epochs', type=int, default=50)
    args = ap.parse_args()
    if args.selftest:
        selftest(args.device)
        log('SELFTEST_OK')
        return
    torch.manual_seed(SEED)
    device = args.device
    tr_a, tr_t = read_corpus('prog1000_sl_al.txt', 1000), read_corpus('prog1000_sl_trace_al.txt', 1000)
    un_a, un_t = read_corpus('prog100_unseen_sl.txt'), read_corpus('prog100_unseen_sl_trace.txt')
    os.makedirs(args.out, exist_ok=True)
    want = lambda a: args.arms == 'all' or a in args.arms.split(',')
    results = []

    def save(res):
        json.dump(res, open(os.path.join(args.out, res['arm'] + '.json'), 'w', encoding='utf-8'), indent=1)
        results.append({k: v for k, v in res.items() if k != 'loss'})
        json.dump(results, open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8'), indent=1)

    p_arms = (('P-LORA-ans', tr_a, un_a), ('P-FFT-ans', tr_a, un_a), ('P-FFT-trace', tr_t, un_t)) + tuple(
        (a, tr_a, un_a) for a in ABL)
    if any(want(a) for a, _, _ in p_arms):
        for arm, tr, un in p_arms:
            if want(arm):
                save(run_p_arm(arm, tr, un, args, device))
    if any(want(a) for a in ('S1-attn-ans', 'S1-attn-trace', 'S1-gdn-ans', 'S1-gdn-trace', 'S1-gdn_neg-ans', 'S1-gdn_neg-trace')):
        for arch in ('attn', 'gdn', 'gdn_neg'):
            for form, tr, un in (('ans', tr_a, un_a), ('trace', tr_t, un_t)):
                if want('S1-%s-%s' % (arch, form)):
                    save(run_s1(arch, form == 'trace', tr, un, args, device, 'S1-%s-%s' % (arch, form), args.s1_epochs))
        base = [r for r in results if r['arm'] == 'S1-attn-ans']
        if base and base[0]['train100']['exact'] >= 95 and base[0]['unseen']['real_ok'] < 0.5 * base[0]['unseen']['real_n']:
            log('dose gate open: Attn-Only overfits 1000 (train100 %d, unseen real %d/%d) -> 10,000 programs x 20 ep'
                % (base[0]['train100']['exact'], base[0]['unseen']['real_ok'], base[0]['unseen']['real_n']))
            big = gen_more([p for p, _ in tr_a + un_a], 10000, 7)
            big_t = [(p, gold_trace(p)) for p, _ in big]
            for arch in ('attn', 'gdn', 'gdn_neg'):
                for form, tr, un in (('ans', big, un_a), ('trace', big_t, un_t)):
                    if want('S1-%s-%s' % (arch, form)):
                        save(run_s1(arch, form == 'trace', tr, un, args, device, 'S1-%s-%s-10k' % (arch, form), 20))
    log('ALLDONE')


if __name__ == '__main__':
    main()
