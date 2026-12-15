# -*- coding: utf-8 -*-
"""Single-record evaluation: exact-match, constant baseline, teacher-forced answer NLL.

One request set per record, all on the deployment condition (the record alone, nothing before
it), plus an optional in-context pass (one predecessor record before it) so the two conditions
trained by the aligned recipe are both reported.

Per record:
  greedy   temp-0 generation until <|im_end|> -> exact string match against gold
  forced   grammar-forced gold answer -> per-token NLL, answer tokens and terminator split
Metrics reported next to each other (HANDOFF section 8): exact k/n, the constant-output
baseline (how many gold answers equal the model's modal output), mean answer NLL, per-digit NLL.

Usage:
  python -I eval_sng.py --corpus night1210/digit16.txt --n 100 --tag a1 [--ctx]
"""
import argparse
import collections
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

USER_PREFIX = '<|im_start|>user\n'
# the corpus format: the assistant turn starts right after the marker
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'
# the model's own chat template with thinking disabled (tokenizer.chat_template in the GGUF:
# add_generation_prompt -> '<|im_start|>assistant\n' + '<think>\n\n</think>\n\n')
ASSISTANT_PREFIX_NOTHINK = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
TURN_END = '<|im_end|>\n'


def gbnf_for(text):
    lits = []
    for ch in text:
        esc = ch.replace('\\', '\\\\').replace('"', '\\"')
        esc = esc.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
        lits.append('"%s"' % esc)
    return 'root ::= ' + ' '.join(lits)


def post(url, payload, timeout=300):
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def force_one(url, prompt, text, accept_empty=False):
    """Logprob of the single token whose text is exactly `text`, given `prompt` (None if the
    sampler emitted anything else). The one-literal grammar admits only that token: a merged
    token ("06" for "0") overshoots the completed root and is rejected.
    `accept_empty`: special tokens are reported with an empty text (the terminator `<|im_end|>`
    comes back as ''), so for them an empty text is the match."""
    r = post(url + '/completion', {
        'prompt': prompt, 'n_predict': 1,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0, 'repeat_penalty': 1.0,
        'n_probs': 1, 'grammar': gbnf_for(text), 'stop': ['<|im_end|>'], 'cache_prompt': True,
    })
    cp = r.get('completion_probabilities') or []
    tok = (cp[0][0] if isinstance(cp[0], list) else cp[0]) if cp else None
    if tok is None:
        return None
    got = tok.get('token') or ''
    if got != text and not (accept_empty and got == ''):
        return None
    return -tok['logprob']


def forced_canonical(url, prompt, answer):
    """Per-character forcing: one request per answer character (the tokenizer splits digit runs
    into single characters, so a gold prefix carried as text tokenizes canonically), then one
    for the terminator."""
    lps, text = [], prompt
    for ch in answer:
        lp = force_one(url, text, ch)
        if lp is None:
            return None, None
        lps.append(lp)
        text += ch
    term = force_one(url, text, '<|im_end|>', accept_empty=True)
    if term is None:
        return None, None
    return lps, term


def forced(url, prompt, answer):
    """Teacher-forced NLL on the canonical token path (one token per answer character).

    Fast path: force the whole answer with one grammar and read the sampled tokens. That is the
    canonical path only while the sampler takes one-character tokens; whenever the model prefers
    a merged token ("06", "060") the per-token logprobs are not per-digit quantities and the
    following steps are conditioned on a different tokenization - seen on the n=2 adapter with
    context (0.62 / 1.46). Such records fall back to per-character forcing."""
    r = post(url + '/completion', {
        'prompt': prompt, 'n_predict': len(answer) + 8,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0, 'repeat_penalty': 1.0,
        'n_probs': 1, 'grammar': gbnf_for(answer), 'stop': ['<|im_end|>'], 'cache_prompt': False,
    })
    cp = r.get('completion_probabilities') or []
    toks = [p[0] if isinstance(p, list) else p for p in cp]
    if toks and (toks[-1].get('token') or '') == '':
        term = -toks[-1]['logprob']
        toks = toks[:-1]
    else:
        term = None
    texts = [p.get('token') or '' for p in toks]
    if term is not None and texts == list(answer):
        return [-p['logprob'] for p in toks], term
    return forced_canonical(url, prompt, answer)


def greedy(url, prompt, n_predict):
    r = post(url + '/completion', {
        'prompt': prompt, 'n_predict': n_predict,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0, 'repeat_penalty': 1.0,
        'stop': ['<|im_end|>'], 'cache_prompt': False,
    })
    return r.get('content') or '', r.get('stop_type')


def summarize(tag, recs, rows, label):
    n = len(rows)
    has_gen = any(r['gen'] is not None for r in rows)
    exact = modal = modal_cnt = gold_modal = None
    stop = {}
    if has_gen:
        exact = sum(1 for r in rows if r['gen'] == r['gold'])
        outs = collections.Counter(r['gen'] for r in rows if r['gen'] is not None)
        modal, modal_cnt = (outs.most_common(1)[0] if outs else ('', 0))
        gold_modal = sum(1 for r in rows if r['gold'] == modal)
        stop = dict(collections.Counter(r['stop'] for r in rows))
    ok = [r for r in rows if r['ans'] is not None]
    ans_nll = sum(sum(r['ans']) for r in ok) / max(len(ok), 1)
    term_nll = sum(r['term'] for r in ok) / max(len(ok), 1)
    width = max((len(r['ans']) for r in ok), default=0)
    per_pos = [sum(r['ans'][j] for r in ok if len(r['ans']) > j) /
               max(sum(1 for r in ok if len(r['ans']) > j), 1) for j in range(width)]
    print('== %s [%s] n=%d ==' % (tag, label, n))
    if has_gen:
        print('  exact-match          %3d / %3d  (%.1f%%)' % (exact, n, 100.0 * exact / max(n, 1)))
        print('  constant baseline    %3d / %3d  (modal output %r x%d)' % (
            gold_modal, n, modal[:40], modal_cnt))
    print('  answer NLL           %.3f nats/record   per-token %s   terminator %.3f   (forced ok %d/%d)' % (
        ans_nll, ' '.join('%.2f' % x for x in per_pos), term_nll, len(ok), n))
    if has_gen:
        print('  stop types           %s' % stop)
    return dict(tag=tag, label=label, n=n, exact=exact, baseline=gold_modal,
                ans_nll=ans_nll, term_nll=term_nll, per_pos=per_pos, forced_ok=len(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--n-predict', type=int, default=32)
    ap.add_argument('--tag', default='')
    ap.add_argument('--ctx', action='store_true',
                    help='also score every record with one predecessor record in the prompt')
    ap.add_argument('--out', default='')
    ap.add_argument('--think', action='store_true',
                    help="use the template's thinking-disabled assistant prefix instead of the "
                         'corpus format (a base-model probe: is the clean-start penalty the '
                         'missing empty <think> block?)')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SRV_NP', '1')),
                    help='parallel requests (must not exceed the server slot count)')
    args = ap.parse_args()
    sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
    from corpus_model import read_corpus

    recs = read_corpus(args.corpus)[:args.n]
    t0 = time.time()

    def one(i):
        """both passes for record i; independent requests, safe to run on a thread pool."""
        p, a = recs[i]
        prompt = USER_PREFIX + p + (ASSISTANT_PREFIX_NOTHINK if args.think else ASSISTANT_PREFIX)
        try:
            gen, stop = greedy(args.url, prompt, args.n_predict)
            f = forced(args.url, prompt, a)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            gen, stop, f = '', 'error:%s' % type(e).__name__, None
        row = dict(i=i, gold=a, gen=gen, stop=stop, ans=f[0] if f else None, term=f[1] if f else 0.0)
        row_c = None
        if args.ctx:
            prev = recs[i - 1] if i else recs[-1]
            prompt_c = (USER_PREFIX + prev[0] + ASSISTANT_PREFIX + prev[1] + TURN_END +
                        USER_PREFIX + p + (ASSISTANT_PREFIX_NOTHINK if args.think else ASSISTANT_PREFIX))
            try:
                fc = forced(args.url, prompt_c, a)
            except (urllib.error.URLError, TimeoutError, OSError):
                fc = None
            row_c = dict(i=i, gold=a, gen=None, stop='n/a', ans=fc[0] if fc else None,
                         term=fc[1] if fc else 0.0)
        return row, row_c

    rows, rows_c = [], []
    # one request at a time when workers == 1 (the original, serialised protocol)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for k, (row, row_c) in enumerate(ex.map(one, range(len(recs)))):
            rows.append(row)
            if args.ctx:
                rows_c.append(row_c)
            if (k + 1) % 25 == 0:
                print('  %d/%d  %.0fs' % (k + 1, len(recs), time.time() - t0), flush=True)
    res = [summarize(args.tag or args.corpus, recs, rows, 'single record')]
    if args.ctx:
        res.append(summarize(args.tag or args.corpus, recs, rows_c, 'one record before it'))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as fo:
            json.dump(dict(summary=res, rows=rows), fo, ensure_ascii=False, indent=1)
    print('  %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
