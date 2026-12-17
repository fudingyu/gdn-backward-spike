# -*- coding: utf-8 -*-
"""Generate paired straight-line prog corpora for Round 30a (answer-only) and Round 30b (state trace),
plus the in-distribution straight-line unseen test set (for Round 28 calibration & Round 30 eval).

Distribution matches night1210/prog100_al.txt (100% straight-line assignments/add-sub, 0 loops,
0 if-else branches):
  - nv in {2, 3} (weighted [1, 2])
  - init values in [-6, 9]
  - n_stmt in [2, 4]
  - statements: 50% copy `xi:=xj` (including self-copy), 50% add/sub `xi:=xi±k` (k in [0, 7])

Outputs (all under night1210/):
  1. prog100_unseen_sl.txt        : 100 unseen straight-line records (answer-only)
  2. prog100_unseen_sl_trace.txt  : exact same 100 unseen prompts, with step-by-step state trace
  3. prog1000_sl_al.txt           : 1000 train + 3 tail dummies, padded with '的' to RECLEN=96
  4. prog1000_sl_trace_al.txt     : exact same 1000 train prompts + trace + 3 dummies, RECLEN=128

Strict deduplication:
  Train (1000) and unseen_sl (100) prompts are mutually disjoint and disjoint from both
  prog100_al.txt (100) and prog100_unseen.txt (100).

Usage:
  python -I night1210/make_prog1000.py
"""
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from corpus_model import (  # noqa: E402
    _exec_simple,
    fmt_prog,
    fmt_prog_answer,
    make_record,
    parse_prog,
    read_corpus,
    run_prog,
)

TOK = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\build-vk\bin\llama-tokenize.exe'
MODEL = os.path.join(ROOT, 'qwen35-08b-f16.gguf')
PAD = '的'
ID_IM_START = 248045
ID_ASST = 74455
ID_END = 248046

N_TRAIN = 1000
N_UNSEEN = 100
RECLEN_ANS = 96
RECLEN_TRACE = 128
SEED = 2026121701


def gen_prog_straight_line(rng):
    """Generate one straight-line register program + step-by-step state trace."""
    nv = rng.choice([2, 3, 3])
    vars_ = ['x%d' % i for i in range(nv)]
    init = {v: rng.randint(-6, 9) for v in vars_}
    n_stmt = rng.randint(2, 4)
    stmts = []
    for _ in range(n_stmt):
        if rng.random() < 0.5:
            tgt = rng.choice(vars_)
            src = rng.choice(vars_)
            stmts.append('%s:=%s' % (tgt, src))
        else:
            tgt = rng.choice(vars_)
            op = rng.choice('+-')
            k = rng.randint(0, 7)
            stmts.append('%s:=%s%s%d' % (tgt, tgt, op, k))
    query = rng.choice(vars_)
    pr = dict(init=init, stmts=stmts, query=query)
    prompt = fmt_prog(pr)

    # Round-trip sanity check + step-by-step trace execution
    parsed = parse_prog(prompt)
    assert parsed is not None and fmt_prog(parsed) == prompt, prompt
    st = dict(init)
    snaps = []
    for s in stmts:
        ok = _exec_simple(st, s)
        assert ok is True, s
        snaps.append('[' + ','.join(str(st[v]) for v in vars_) + ']')
    final_v = st[query]
    assert final_v == run_prog(pr), (final_v, run_prog(pr))

    ans_only = fmt_prog_answer(final_v)
    ans_trace = ' '.join(snaps) + ' ; ' + ans_only
    return prompt, ans_only, ans_trace, init[query], final_v


def tok_ids_file(path):
    p = subprocess.run(
        [TOK, '-m', MODEL, '-f', path, '--ids'],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
    )
    if p.returncode != 0:
        raise RuntimeError('llama-tokenize failed (rc=%d): %s' % (p.returncode, p.stderr[:300]))
    m = re.search(r'\[([\d,\s]+)\]', p.stdout)
    if not m:
        raise RuntimeError('could not parse token ids from llama-tokenize stdout')
    ids = [int(x) for x in m.group(1).split(',')]
    starts = [i for i, x in enumerate(ids) if x == ID_IM_START]
    lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [len(ids) - starts[-1]]
    return ids, lens


def count_mask_prompt_supervised(ids):
    """Exact mirror of common.cpp GGML_OPT_MASK_PROMPT=1 state machine."""
    st = 0
    sup = 0
    for p in range(1, len(ids)):
        if st == 0:
            if ids[p] == ID_ASST:
                st = 1
        elif st == 1:
            st = 2
        else:
            sup += 1
            if ids[p] == ID_END:
                st = 0
    return sup


def write_padded_aligned(recs, L, dst_name):
    tmp1 = os.path.join(HERE, '_tmp_prog1000_check1.txt')
    tmp2 = os.path.join(HERE, '_tmp_prog1000_check2.txt')
    try:
        with open(tmp1, 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(recs))
        _, lens = tok_ids_file(tmp1)
        n = len(recs)
        assert len(lens) == 2 * n, (dst_name, len(lens), 2 * n)
        rlens = [lens[2 * i] + lens[2 * i + 1] for i in range(n)]
        print('%s: raw token len min/med/max = %d / %d / %d (target L=%d)' % (
            dst_name, min(rlens), sorted(rlens)[n // 2], max(rlens), L))
        if max(rlens) > L:
            raise SystemExit('ERROR: %s max record len %d > target L=%d' % (dst_name, max(rlens), L))

        padded = [r + PAD * (L - rl) for r, rl in zip(recs, rlens)]
        with open(tmp2, 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(padded))
        _, lens2 = tok_ids_file(tmp2)
        assert len(lens2) == 2 * n, len(lens2)
        bad = [i for i in range(n) if lens2[2 * i] + lens2[2 * i + 1] != L]
        if bad:
            raise SystemExit('ERROR: %s padding mismatch on %d records (first: %s)' % (dst_name, len(bad), bad[:5]))

        # Append 3 tail dummies (Bug 2: keeps all N_TRAIN real records clean-start)
        final_recs = padded + [padded[0]] * 3
        dst = os.path.join(HERE, dst_name)
        with open(dst, 'w', encoding='utf-8', newline='\n') as f:
            f.write(''.join(final_recs))

        ids_f, lf = tok_ids_file(dst)
        assert len(lf) == 2 * (n + 3), len(lf)
        assert all(lf[2 * i] + lf[2 * i + 1] == L for i in range(n + 3))
        assert len(ids_f) == (n + 3) * L, (len(ids_f), (n + 3) * L)
        sup = count_mask_prompt_supervised(ids_f)
        print('  wrote %s: records=%d (+3 tail), total_tokens=%d, MASK=1 supervised=%d (%.1f%%)' % (
            dst_name, n, len(ids_f), sup, 100.0 * sup / len(ids_f)))
    finally:
        for p in (tmp1, tmp2):
            if os.path.exists(p):
                os.remove(p)


def main():
    blacklist = set()
    for name, limit in [('prog100_al.txt', 100), ('prog100_unseen.txt', 100)]:
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            recs = read_corpus(path)[:limit]
            blacklist.update(p for p, _ in recs)
    print('blacklist prompts loaded:', len(blacklist))

    rng = random.Random(SEED)
    items = []
    seen = set(blacklist)
    tries = 0
    total_need = N_UNSEEN + N_TRAIN
    while len(items) < total_need and tries < 200000:
        tries += 1
        prompt, ans_only, ans_trace, init_q, final_v = gen_prog_straight_line(rng)
        if prompt in seen:
            continue
        seen.add(prompt)
        items.append((prompt, ans_only, ans_trace, init_q, final_v))
    assert len(items) == total_need, (len(items), total_need)

    unseen_items = items[:N_UNSEEN]
    train_items = items[N_UNSEEN:]

    # Sanity stats on unseen shortcut baseline (gold == queried variable's init value)
    copy_init_q = sum(1 for _, _, _, iq, fv in unseen_items if iq == fv)
    print('generated %d unseen_sl + %d train_sl (tries=%d); unseen copy-queried-init baseline = %d/%d' % (
        len(unseen_items), len(train_items), tries, copy_init_q, len(unseen_items)))

    # 1 & 2: Unseen test sets (unpadded, single-record eval)
    p_unseen = os.path.join(HERE, 'prog100_unseen_sl.txt')
    with open(p_unseen, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(make_record(p, a) for p, a, _, _, _ in unseen_items))
    print('wrote', p_unseen)

    p_unseen_tr = os.path.join(HERE, 'prog100_unseen_sl_trace.txt')
    with open(p_unseen_tr, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(make_record(p, at) for p, _, at, _, _ in unseen_items))
    print('wrote', p_unseen_tr)

    # 3 & 4: Padded aligned train sets
    train_ans_recs = [make_record(p, a) for p, a, _, _, _ in train_items]
    train_tr_recs = [make_record(p, at) for p, _, at, _, _ in train_items]
    write_padded_aligned(train_ans_recs, RECLEN_ANS, 'prog1000_sl_al.txt')
    write_padded_aligned(train_tr_recs, RECLEN_TRACE, 'prog1000_sl_trace_al.txt')

    print('sample 30a:', train_ans_recs[0].replace('\n', ' '))
    print('sample 30b:', train_tr_recs[0].replace('\n', ' '))


if __name__ == '__main__':
    main()
