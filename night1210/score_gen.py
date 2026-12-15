# -*- coding: utf-8 -*-
"""Score model generations against exact gold answers.

Reads a JSONL produced by eval_gen.py:
  {"i": <idx>, "family": ..., "prompt": ..., "gold": ..., "gen": "...", "finish": ...}
Writes a JSON summary with per-family exact-match accuracy and failure taxonomy.

Scoring is semantic where possible (not string equality):
  grid : last [UDLR]{2,} run in the generation; scored correct if it equals the gold
         move string. A separate "legal" flag says whether the model's move string at
         least traces a valid path from start to goal (distinguishes "wrong path" from
         "right path, wrong notation").
  prog : last {"value": N} object; compared as an integer.
  cont : last JSON object with "ops"; validated by replaying it against the container
         rules (final state must equal the target, steps within the cap). This accepts
         any correct plan, not just the corpus's own plan.

Usage:
  python -I score_gen.py --jsonl night1210/gen_e5best_ood.jsonl --out night1210/score_e5best_ood.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import (parse_grid, parse_cont, parse_prog, solve_grid, apply_ops, family)

MOVE_RE = re.compile(r'[UDLR]{2,}')
VALUE_RE = re.compile(r'\{\s*"value"\s*:\s*(-?\d+)\s*\}')


def score_grid(gold, gen):
    """gold is '<MOVES> ; path'; generation may contain reasoning."""
    gold_moves = gold.split(';')[0].strip()
    runs = MOVE_RE.findall(gen)
    if not runs:
        return dict(ok=False, legal=False, got=None, reason='no_moves')
    got = runs[-1]
    ok = got == gold_moves
    return dict(ok=ok, legal=None, got=got, gold=gold_moves,
                reason='match' if ok else 'mismatch')


def check_grid_legal(prompt, moves):
    """Replay the model's move string on the real grid; True iff it ends at the goal."""
    g = parse_grid(prompt)
    if g is None:
        return None
    r, c = g['start']
    obs = set(g['obs'])
    unlocked = False
    for ch in moves:
        dr, dc = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}[ch]
        r, c = r + dr, c + dc
        if not (0 <= r < g['H'] and 0 <= c < g['W']):
            return False
        if (r, c) in obs:
            return False
        if g['door'] is not None and (r, c) == g['door'] and not unlocked:
            return False
        if g['switch'] is not None and (r, c) == g['switch']:
            unlocked = True
    return (r, c) == g['goal']


def score_prog(gold, gen):
    gold_v = int(re.search(r'-?\d+', gold).group(0))
    vals = VALUE_RE.findall(gen)
    if not vals:
        return dict(ok=False, got=None, gold=gold_v, reason='no_value')
    got = int(vals[-1])
    return dict(ok=got == gold_v, got=got, gold=gold_v,
                reason='match' if got == gold_v else 'mismatch')


JSON_OBJ_RE = re.compile(r'\{[^{}]*"ops"[^{}]*\}', re.S)


def score_cont(prompt, gold, gen):
    c = parse_cont(prompt)
    gold_ops = [tuple(o) for o in json.loads(gold)['ops']]
    gold_steps = len(gold_ops)
    m = JSON_OBJ_RE.findall(gen)
    if not m:
        return dict(ok=False, steps=None, gold_steps=gold_steps, reason='no_json')
    try:
        obj = json.loads(m[-1])
        raw_ops = obj['ops']
        ops = []
        for o in raw_ops:
            if not isinstance(o, (list, tuple)) or len(o) != 3:
                return dict(ok=False, steps=None, gold_steps=gold_steps,
                            reason='bad_op_shape')
            ops.append(tuple(int(x) for x in o))
    except Exception as e:
        return dict(ok=False, steps=None, gold_steps=gold_steps, reason='bad_json:%s' % type(e).__name__)
    if c is None:
        return dict(ok=False, steps=len(ops), gold_steps=gold_steps, reason='bad_prompt')
    ok, fin, why = apply_ops(c, ops)
    if not ok:
        return dict(ok=False, steps=len(ops), gold_steps=gold_steps, reason=why)
    if fin != c['target']:
        return dict(ok=False, steps=len(ops), gold_steps=gold_steps, reason='wrong_target')
    if len(ops) > c['step_cap']:
        return dict(ok=False, steps=len(ops), gold_steps=gold_steps, reason='over_cap')
    return dict(ok=True, steps=len(ops), gold_steps=gold_steps, reason='match',
                optimal=(len(ops) == gold_steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jsonl', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.jsonl, encoding='utf-8') if l.strip()]
    per = {}
    for r in rows:
        fam = r['family']
        d = per.setdefault(fam, dict(n=0, ok=0, reasons={}, legal=0, optimal=0, no_moves=0))
        d['n'] += 1
        gen = r.get('gen') or ''
        if fam == 'grid':
            s = score_grid(r['gold'], gen)
            if s['got'] is not None:
                lg = check_grid_legal(r['prompt'], s['got'])
                s['legal'] = lg
                if lg:
                    d['legal'] += 1
        elif fam == 'prog':
            s = score_prog(r['gold'], gen)
        elif fam == 'cont':
            s = score_cont(r['prompt'], r['gold'], gen)
            if s.get('optimal'):
                d['optimal'] += 1
        else:
            s = dict(ok=False, reason='unknown_family')
        d['ok'] += 1 if s['ok'] else 0
        d['reasons'][s['reason']] = d['reasons'].get(s['reason'], 0) + 1

    total = sum(v['n'] for v in per.values())
    ok = sum(v['ok'] for v in per.values())
    summary = dict(
        jsonl=args.jsonl, n=total, ok=ok, acc=ok / total if total else 0.0,
        families={k: dict(n=v['n'], ok=v['ok'], acc=v['ok'] / v['n'] if v['n'] else 0.0,
                          reasons=v['reasons'], legal=v['legal'], optimal=v['optimal'])
                  for k, v in per.items()})
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
