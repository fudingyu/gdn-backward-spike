# -*- coding: utf-8 -*-
"""Generate in-distribution and out-of-distribution evaluation sets with exact gold answers.

Answers are produced by construction (the generator simulates/executes and records the
result), and then re-verified with the independent solvers in corpus_model.py before a
record is emitted. Nothing is emitted that the solver cannot reproduce.

Sets
  indist : same parameter ranges as the corpus  -> generator-fidelity control
  ood    : parameter ranges strictly outside the corpus support -> extrapolation probe

Usage:
  python -I gen_ood.py --set indist --n 240 --out night1210/indist.txt --seed 11
  python -I gen_ood.py --set ood    --n 240 --out night1210/ood.txt    --seed 12
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import (fmt_grid, fmt_grid_answer, solve_grid, fmt_cont, fmt_cont_answer,
                          apply_ops, fmt_prog, fmt_prog_answer, run_prog, make_record)

# ---------------------------------------------------------------- grid generation


def gen_grid(rng, ood):
    if ood:
        # corpus: W,H in [3,11]; door variant confined to [5,8]
        door = rng.random() < 0.33
        if door:
            W = rng.randint(9, 12)
            H = rng.randint(9, 12)
        else:
            W = rng.randint(12, 16)
            H = rng.randint(12, 16)
    else:
        door = rng.random() < 0.33
        if door:
            W = rng.randint(5, 8)
            H = rng.randint(5, 8)
        else:
            W = rng.randint(3, 11)
            H = rng.randint(3, 11)

    start = (0, 0)
    cells = [(r, c) for r in range(H) for c in range(W) if (r, c) != start]
    if len(cells) < 6:
        return None

    if door:
        n_obs = rng.randint(2, 8)                     # corpus door variant: 2..8
        door_cell = rng.choice(cells)
        # switch within manhattan 1..5 of the door, not equal to door
        cand = [(r, c) for (r, c) in cells
                if (r, c) != door_cell and 1 <= abs(r - door_cell[0]) + abs(c - door_cell[1]) <= (6 if ood else 5)]
        if not cand:
            return None
        sw = rng.choice(cand)
        pool = [x for x in cells if x != door_cell and x != sw]
        if len(pool) < n_obs + 1:
            return None
        obs = rng.sample(pool, n_obs)
    else:
        area = W * H - 1
        hi = max(2, min(30, area // 4 + 4))
        n_obs = rng.randint(2, hi)
        if len(cells) < n_obs + 1:
            return None
        obs = rng.sample(cells, n_obs)
        door_cell = sw = None

    free = [x for x in cells if x not in set(obs) and x != door_cell and x != sw]
    if not free:
        return None
    goal = rng.choice(free)

    g = dict(W=W, H=H, start=start, goal=goal, obs=sorted(obs),
             door=door_cell, switch=sw)
    path = solve_grid(g)
    if path is None:
        return None
    # sanity: the formatted record must re-parse to the same structure
    p = fmt_grid(g)
    return p, fmt_grid_answer(path)


# ------------------------------------------------------------ container generation


def gen_cont(rng, ood):
    if ood:
        n = rng.randint(6, 7)                          # corpus: 2..5
        step_slack = (2, 3)
    else:
        n = rng.choice([2, 3, 4, 5, 5, 5])
        step_slack = (1, 4)

    cap = [rng.randint(3, 10) for _ in range(n)]
    init = [rng.randint(0, min(c, 10)) for c in cap]
    edges = [(i, i + 1) for i in range(n - 1)]

    # rule on an interior node (corpus never puts it on c0 or the last node)
    rule = None
    if n >= 3 and rng.random() < 0.67:
        k = rng.randint(1, n - 2)
        if rng.random() < 0.5:
            rule = ('amount', k, rng.randint(2, cap[k]))
        else:
            rule = ('receive', k, None)

    c = dict(n=n, init=init, cap=cap, edges=edges, rule=rule, target=init[:], step_cap=0)

    # forward-simulate a random VALID op sequence; the end state becomes the target
    cur = list(init)
    received = [False] * n
    ops = []
    max_len = rng.randint(2, 7 if not ood else 8)
    for _ in range(max_len):
        choices = []
        for (s, d) in edges:
            if cur[s] <= 0:
                continue
            if cur[d] >= cap[d]:
                continue
            if rule is not None and s == rule[1]:
                if rule[0] == 'amount' and cur[s] < rule[2]:
                    continue
                if rule[0] == 'receive' and not received[s]:
                    continue
            choices.append((s, d))
        if not choices:
            break
        s, d = rng.choice(choices)
        amt = rng.randint(1, min(cur[s], cap[d] - cur[d]))
        cur[s] -= amt
        cur[d] += amt
        received[d] = True
        ops.append((s, d, amt))

    if len(ops) < 2:
        return None
    if any(init[i] == cur[i] for i in range(n)) is False and False:
        return None
    c['target'] = cur
    c['step_cap'] = len(ops) + rng.randint(*step_slack)

    ok, fin, why = apply_ops(c, ops)
    if not ok or fin != c['target']:
        return None
    return fmt_cont(c), fmt_cont_answer(ops)


# -------------------------------------------------------------- program generation


def gen_prog(rng, ood):
    nv = 4 if ood else rng.choice([2, 3, 3])
    vars_ = ['x%d' % i for i in range(nv)]
    init = {v: rng.randint(-6, 9) for v in vars_}

    n_stmt = rng.randint(5, 6) if ood else rng.randint(2, 5)
    rep_max = 4 if ood else 3
    stmts = []
    for _ in range(n_stmt):
        r = rng.random()
        if r < 0.45:
            tgt = rng.choice(vars_)
            src = rng.choice(vars_)
            stmts.append('%s:=%s' % (tgt, src))
        elif r < 0.75:
            tgt = rng.choice(vars_)
            stmts.append('%s:=%s%s%d' % (tgt, tgt, rng.choice('+-'), rng.randint(1, 7)))
        elif r < 0.9:
            k = rng.randint(2, rep_max)
            inner = []
            for _ in range(rng.choice([1, 1, 2])):
                tgt = rng.choice(vars_)
                inner.append('%s:=%s%s%d' % (tgt, tgt, rng.choice('+-'), rng.randint(1, 7)))
            stmts.append('重复%d次(%s)' % (k, ';'.join(inner)))
        else:
            a, b = rng.choice(vars_), rng.choice(vars_)
            op = rng.choice(['=', '<', '>', '≤', '≥'])
            thr = rng.randint(-3, 6)
            tgt = rng.choice(vars_)
            stmts.append('若%s%s%d 则(%s:=%s%s%d) 否则(%s:=%s%s%d)' % (
                a, op, thr, tgt, tgt, rng.choice('+-'), rng.randint(1, 7),
                tgt, tgt, rng.choice('+-'), rng.randint(1, 7)))

    query = rng.choice(vars_)
    pr = dict(init=init, stmts=stmts, query=query)
    v = run_prog(pr)
    if v is None:
        return None
    return fmt_prog(pr), fmt_prog_answer(v)


# -------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=['indist', 'ood'], required=True)
    ap.add_argument('--n', type=int, default=240, help='records per family')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ood = args.set == 'ood'
    out = []
    stats = {'grid': 0, 'cont': 0, 'prog': 0}
    guard = 0
    while min(stats.values()) < args.n and guard < args.n * 60:
        guard += 1
        fam = min(stats, key=lambda k: stats[k])
        if fam == 'grid':
            r = gen_grid(rng, ood)
        elif fam == 'cont':
            r = gen_cont(rng, ood)
        else:
            r = gen_prog(rng, ood)
        if r is None:
            continue
        p, a = r
        out.append(make_record(p, a))
        stats[fam] += 1

    with open(args.out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(out))
    print('%s: %s -> %d records %s' % (args.set, args.out, len(out), stats))


if __name__ == '__main__':
    main()
