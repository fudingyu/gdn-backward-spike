# -*- coding: utf-8 -*-
"""Run generation-based evaluation against a running llama-server.

Protocol (identical for every model so the comparison is fair):
  prompt  = the corpus's own user turn + "<|im_start|>assistant\n"
  decode  = greedy (temp 0, top_k 1), stop at "<|im_end|>", n_predict configurable
  record  = {i, family, prompt, gold, gen, stop_type, n_pred}

Why greedy and why a small n_predict: the corpus answers are emitted immediately after
"assistant\n" with no reasoning block, so a model that learned the task answers within a
few dozen tokens. A model that instead rambles is scored as "no answer", which is a real
and reportable outcome - loss cannot see it. The scorer reports answer-rate separately
from accuracy so a formatting win is never confused with a correctness win.

The server must already be running (started by the caller with or without --lora).

Usage:
  python -I eval_gen.py --corpus night1210/holdout20.txt --out night1210/gen_base_hold.jsonl \
      --url http://127.0.0.1:18099 --per-family 40 --n-predict 96 --tag base_hold
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_model import read_corpus, family

USER_PREFIX = '<|im_start|>user\n'
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'


def post(url, payload, timeout):
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--per-family', type=int, default=40, help='0 = all')
    ap.add_argument('--n-predict', type=int, default=96)
    ap.add_argument('--tag', default='')
    ap.add_argument('--timeout', type=float, default=180.0)
    ap.add_argument('--append', action='store_true')
    args = ap.parse_args()

    recs = read_corpus(args.corpus)
    picked = []
    counts = {}
    for p, a in recs:
        f = family(p)
        if args.per_family > 0 and counts.get(f, 0) >= args.per_family:
            continue
        counts[f] = counts.get(f, 0) + 1
        picked.append((f, p, a))

    done = set()
    if args.append and os.path.exists(args.out):
        for line in open(args.out, encoding='utf-8'):
            if line.strip():
                done.add(json.loads(line)['i'])
        print('resuming: %d already done' % len(done))

    mode = 'a' if args.append else 'w'
    t0 = time.time()
    n_ok = 0
    with open(args.out, mode, encoding='utf-8') as fo:
        for i, (f, p, a) in enumerate(picked):
            if i in done:
                continue
            prompt = USER_PREFIX + p + ASSISTANT_PREFIX
            payload = {
                'prompt': prompt,
                'n_predict': args.n_predict,
                'temperature': 0.0,
                'top_k': 1,
                'top_p': 1.0,
                'min_p': 0.0,
                'repeat_penalty': 1.0,
                'stop': ['<|im_end|>'],
                'cache_prompt': False,
            }
            try:
                r = post(args.url + '/completion', payload, args.timeout)
                gen = r.get('content') or ''
                stop_type = r.get('stop_type')
                n_pred = (r.get('timings') or {}).get('predicted_n')
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                gen, stop_type, n_pred = '', 'error:%s' % type(e).__name__, None
            fo.write(json.dumps(dict(i=i, family=f, prompt=p, gold=a, gen=gen,
                                     stop_type=stop_type, n_pred=n_pred, tag=args.tag),
                                ensure_ascii=False) + '\n')
            fo.flush()
            n_ok += 1
            if n_ok % 10 == 0:
                el = time.time() - t0
                print('  %d/%d  %.1fs elapsed  %.1fs/item' % (n_ok, len(picked) - len(done), el,
                                                             el / n_ok), flush=True)
    print('%s: wrote %d rows -> %s in %.0fs' % (args.tag or args.out, n_ok, args.out,
                                                time.time() - t0))


if __name__ == '__main__':
    main()
