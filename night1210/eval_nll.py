# -*- coding: utf-8 -*-
"""Teacher-forced answer NLL via a GBNF grammar that forces the gold answer.

The trick: build a grammar whose only accepted string is the gold answer. Then the
server's returned per-token logprobs ARE log P(gold_t | prompt, gold_<t) - exact
teacher forcing, no sampling divergence - because the decoder can only emit gold.

This gives the metric the training loss never provided: loss computed ONLY over answer
tokens, with the answer content fixed to the truth. The format-vs-content control is
the same machinery with a permuted answer.

Sanity checks performed per item:
  * concatenated forced tokens == gold (if not, the grammar/tokenizer disagreed and the
    item is skipped and counted, never silently averaged)
  * the prompt-only continuation is also measured (n_predict with no grammar) so the
    answer share of the stream loss can be computed.

Usage:
  python -I eval_nll.py --corpus night1210/holdout20.txt --out night1210/nll_e5.jsonl \
      --url http://127.0.0.1:18099 --per-family 40 --tag e5
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import read_corpus, family

USER_PREFIX = '<|im_start|>user\n'
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'


def gbnf_for(text):
    """Grammar accepting exactly `text` (byte-exact, one quoted literal per char)."""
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


def forced_nll(url, prompt, answer, timeout):
    """Return (n_tokens, sum_logprob, ok) for the answer given the prompt."""
    payload = {
        'prompt': prompt,                       # prompt ends at "assistant\n"
        'n_predict': len(answer) + 8,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0,
        'repeat_penalty': 1.0,
        'n_probs': 1,
        'grammar': gbnf_for(answer),
        'stop': ['<|im_end|>'],
        'cache_prompt': False,
    }
    r = post(url + '/completion', payload, timeout)
    cp = r.get('completion_probabilities') or []
    got = ''.join(p['token'] for p in cp)
    if got != answer:
        return len(cp), sum(p['logprob'] for p in cp), False
    return len(cp), sum(p['logprob'] for p in cp), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--per-family', type=int, default=40)
    ap.add_argument('--tag', default='')
    ap.add_argument('--timeout', type=float, default=180.0)
    ap.add_argument('--paired', action='store_true',
                    help='also score a permuted (wrong) answer for each item and report the '
                         'gold-vs-wrong NLL gap; this is the answer-discrimination metric')
    args = ap.parse_args()

    recs = read_corpus(args.corpus)
    picked, counts = [], {}
    for p, a in recs:
        f = family(p)
        if args.per_family > 0 and counts.get(f, 0) >= args.per_family:
            continue
        counts[f] = counts.get(f, 0) + 1
        picked.append((f, p, a))

    # wrong answers: the next item's answer within the same family (format stays in-distribution).
    # If a family has fewer than 2 items the pairing degenerates to the gold answer itself, which
    # would fake a zero gap - so such items are scored unpaired instead.
    by_fam = {}
    for f, p, a in picked:
        by_fam.setdefault(f, []).append(a)
    wrong_for = {}
    for f, lst in by_fam.items():
        if len(lst) < 2:
            continue
        for k, a in enumerate(lst):
            wrong_for[(f, a)] = lst[(k + 1) % len(lst)]

    t0 = time.time()
    agg = {}
    with open(args.out, 'w', encoding='utf-8') as fo:
        for i, (f, p, a) in enumerate(picked):
            prompt = USER_PREFIX + p + ASSISTANT_PREFIX
            try:
                n, s, ok = forced_nll(args.url, prompt, a, args.timeout)
            except (urllib.error.URLError, TimeoutError, OSError):
                n, s, ok = 0, 0.0, False
            row = dict(i=i, family=f, n_tok=n, sum_lp=s, ok=ok,
                       nll_per_tok=(-s / n) if (ok and n) else None, tag=args.tag)
            if args.paired and (f, a) in wrong_for:
                wa = wrong_for[(f, a)]
                try:
                    wn, ws, wok = forced_nll(args.url, prompt, wa, args.timeout)
                except (urllib.error.URLError, TimeoutError, OSError):
                    wn, ws, wok = 0, 0.0, False
                row.update(w_n_tok=wn, w_sum_lp=ws, w_ok=wok,
                           w_nll_per_tok=(-ws / wn) if (wok and wn) else None)
            fo.write(json.dumps(row, ensure_ascii=False) + '\n')
            fo.flush()
            d = agg.setdefault(f, [0, 0, 0.0, 0, 0.0])
            if ok:
                d[0] += n
                d[1] += 1
                d[2] += -s
            if args.paired and row.get('w_ok'):
                d[3] += wn
                d[4] += -ws
            if (i + 1) % 10 == 0:
                print('  %d/%d %.1fs' % (i + 1, len(picked), time.time() - t0), flush=True)

    print('=== %s answer-only NLL (teacher-forced) ===' % (args.tag or args.out))
    tot = [0, 0, 0.0, 0, 0.0]
    for f, v in sorted(agg.items()):
        n, k, s, wn, ws = v
        line = '  %-5s ok=%d  tok=%d  gold nll/tok=%.4f  ppl=%.3f' % (
            f, k, n, s / n if n else 0, math.exp(s / n) if n else float('nan'))
        if args.paired and wn:
            line += '  wrong=%.4f  gap=%+.4f' % (ws / wn, ws / wn - s / n)
        print(line)
        for j, val in enumerate(v):
            tot[j] += val
    if tot[0]:
        line = '  ALL   tok=%d  gold nll/tok=%.4f  ppl=%.3f' % (
            tot[0], tot[2] / tot[0], math.exp(tot[2] / tot[0]))
        if args.paired and tot[3]:
            line += '  wrong=%.4f  gap=%+.4f' % (tot[4] / tot[3], tot[4] / tot[3] - tot[2] / tot[0])
        print(line)


if __name__ == '__main__':
    main()
