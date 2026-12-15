# -*- coding: utf-8 -*-
"""Discriminative evaluation: does the model map THIS question to THIS answer?

Why this metric
---------------
Every metric used before tonight can be passed without solving anything:
  * training loss  - dominated by templated prompt tokens (answer tokens are ~20% of the
    stream) and, as measured tonight, is essentially unchanged (0.5122 vs 0.5135) when the
    answer content is permuted. It is a FORMAT metric.
  * stream perplexity - same composition problem.
  * answer-only NLL   - low if the answer string is merely a common string; it does not test
    whether the answer was selected FOR this prompt.
The test that cannot be faked is a forced choice: hold the prompt fixed, put the item's own
answer in a candidate set together with answers belonging to OTHER items of the same family
(all of them well-formed, in-distribution strings), and ask which one the model prefers.

Metrics per item (all from teacher-forced logprobs: a GBNF grammar forces the candidate, so
the returned per-token logprob is exactly log P(candidate_t | prompt, candidate_<t)):
  rank       position of the gold answer among the K candidates (1 = best)
  top1       rank == 1
  swap_gap   NLL(gold | a different prompt) - NLL(gold | this prompt)
             a model that reads the question pays for the swap; one that ignores it does not

Chance levels are computed per item (1/K for top1) and reported alongside.

Usage:
  python -I eval_disc.py --corpus night1210/holdout20.txt --out night1210/disc_base.jsonl \
      --url http://127.0.0.1:18099 --per-family 30 --k 5 --tag base
"""
import argparse
import copy
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import (read_corpus, family, parse_grid, fmt_grid, solve_grid,
                          parse_cont, fmt_cont, parse_prog, fmt_prog, run_prog)

USER_PREFIX = '<|im_start|>user\n'
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'


def gbnf_for(text):
    lits = []
    for ch in text:
        esc = ch.replace('\\', '\\\\').replace('"', '\\"')
        esc = esc.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
        lits.append('"%s"' % esc)
    return 'root ::= ' + ' '.join(lits)


def post(url, payload, timeout):
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def forced(url, prompt, answer, timeout, cache=False):
    """Mean NLL per token of `answer` given `prompt`, or None if the grammar disagreed."""
    payload = dict(prompt=prompt, n_predict=len(answer) + 8, temperature=0.0, top_k=1,
                   top_p=1.0, min_p=0.0, repeat_penalty=1.0, n_probs=1,
                   grammar=gbnf_for(answer), stop=['<|im_end|>'], cache_prompt=cache)
    r = post(url + '/completion', payload, timeout)
    cp = r.get('completion_probabilities') or []
    if ''.join(p['token'] for p in cp) != answer:
        return None
    n = len(cp)
    return -sum(p['logprob'] for p in cp) / n if n else None


def wrong_prompt_for(fam, prompt, rng):
    """A same-family prompt whose correct answer differs (minimal edit, invariant-preserving)."""
    if fam == 'grid':
        g = parse_grid(prompt)
        if g is None:
            return None
        free = [(r, c) for r in range(g['H']) for c in range(g['W'])
                if (r, c) not in set(g['obs']) and (r, c) != g['goal'] and (r, c) != (0, 0)
                and (r, c) != g['door'] and (r, c) != g['switch']]
        if not free:
            return None
        g2 = copy.deepcopy(g)
        g2['goal'] = free[rng.randrange(len(free))]
        if solve_grid(g2) is None:
            return None
        return fmt_grid(g2)
    if fam == 'cont':
        c = parse_cont(prompt)
        if c is None:
            return None
        # move one unit between containers: the total is preserved (a corpus invariant), so
        # the edited prompt is still a well-formed instance whose answer differs.
        for i in range(c['n']):
            for j in range(c['n']):
                if i == j or c['target'][i] <= 0 or c['target'][j] >= c['cap'][j]:
                    continue
                c2 = copy.deepcopy(c)
                c2['target'][i] -= 1
                c2['target'][j] += 1
                if c2['target'] != c['target']:
                    return fmt_cont(c2)
        return None
    if fam == 'prog':
        pr = parse_prog(prompt)
        if pr is None:
            return None
        v1 = run_prog(pr)
        for _ in range(30):
            pr2 = copy.deepcopy(pr)
            k = rng.choice(list(pr2['init']))
            pr2['init'][k] += rng.choice([1, -1, 2, -2])
            v2 = run_prog(pr2)
            if v1 is not None and v2 is not None and v1 != v2:
                return fmt_prog(pr2)
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--per-family', type=int, default=30)
    ap.add_argument('--k', type=int, default=5, help='candidates per item, gold included')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--tag', default='')
    ap.add_argument('--timeout', type=float, default=180.0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    recs = read_corpus(args.corpus)
    picked, counts = [], {}
    for p, a in recs:
        f = family(p)
        if args.per_family > 0 and counts.get(f, 0) >= args.per_family:
            continue
        counts[f] = counts.get(f, 0) + 1
        picked.append((f, p, a))

    # distractor pool: answers of OTHER items, same family (well-formed, wrong for this prompt)
    pool = {}
    for f, p, a in picked:
        pool.setdefault(f, []).append(a)
    # a candidate set needs at least one distractor per family, otherwise every item is skipped
    thin = [f for f, lst in pool.items() if len(lst) < 2]
    if thin:
        sys.exit('ABORT: --per-family must be >= 2 (families with <2 items: %s)' % ', '.join(thin))

    t0 = time.time()
    agg = {}
    with open(args.out, 'w', encoding='utf-8') as fo:
        for i, (f, p, a) in enumerate(picked):
            prompt = USER_PREFIX + p + ASSISTANT_PREFIX
            others = [x for x in pool[f] if x != a]
            rng.shuffle(others)
            cands = [a] + others[:args.k - 1]

            scores = [forced(args.url, prompt, c, args.timeout, cache=(j > 0))
                      for j, c in enumerate(cands)]
            valid = [(s, c) for s, c in zip(scores, cands) if s is not None]
            wp = wrong_prompt_for(f, p, rng)
            n_wp = forced(args.url, USER_PREFIX + wp + ASSISTANT_PREFIX, a, args.timeout) if wp else None

            if scores[0] is None or len(valid) < 2:
                fo.write(json.dumps(dict(i=i, family=f, skipped=True, tag=args.tag)) + '\n')
                fo.flush()
                continue
            gold = scores[0]
            rank = 1 + sum(1 for s, c in valid if c != a and s < gold)
            row = dict(i=i, family=f, n_gold=gold, rank=rank, k=len(valid),
                       top1=rank == 1, swap_gap=(n_wp - gold) if n_wp is not None else None,
                       tag=args.tag)
            fo.write(json.dumps(row, ensure_ascii=False) + '\n')
            fo.flush()

            d = agg.setdefault(f, dict(n=0, top1=0, rank=0.0, chance=0.0, swap=0.0, sn=0))
            d['n'] += 1
            d['top1'] += 1 if row['top1'] else 0
            d['rank'] += rank
            d['chance'] += 1.0 / len(valid)
            if row['swap_gap'] is not None:
                d['swap'] += row['swap_gap']
                d['sn'] += 1
            if (i + 1) % 10 == 0:
                print('  %d/%d %.0fs' % (i + 1, len(picked), time.time() - t0), flush=True)

    print('=== %s discriminative eval (K=%d) ===' % (args.tag or args.out, args.k))
    tn = t1 = 0
    tr = tc = ts = 0.0
    tsn = 0
    for f, d in sorted(agg.items()):
        print('  %-5s n=%3d  top1=%.3f (chance %.3f)  mean rank %.2f  prompt-swap gap %+.4f' % (
            f, d['n'], d['top1'] / d['n'], d['chance'] / d['n'], d['rank'] / d['n'],
            d['swap'] / d['sn'] if d['sn'] else float('nan')))
        tn += d['n']
        t1 += d['top1']
        tr += d['rank']
        tc += d['chance']
        ts += d['swap']
        tsn += d['sn']
    if tn:
        print('  ALL   n=%3d  top1=%.3f (chance %.3f)  mean rank %.2f  prompt-swap gap %+.4f' % (
            tn, t1 / tn, tc / tn, tr / tn, ts / tsn if tsn else float('nan')))


if __name__ == '__main__':
    main()
