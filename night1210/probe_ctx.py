# -*- coding: utf-8 -*-
"""P0 probe: does the server-side answer NLL depend on the context the training window had?

Training windows pack ~8 consecutive records, so a record's answer tokens are always predicted
with the preceding records in context (KV + recurrent state). The evaluator prompts one record
alone. This script measures, per record, the teacher-forced answer NLL under
  single : the record alone (what eval_nll.py does)
  prefix : all preceding corpus records (what the training window looks like)
  other  : an unrelated same-length context (records from the tail of the corpus)
If prefix << single, the train/eval 2x gap is a context mismatch, not an adapter-scale bug.

Usage:
  python -I probe_ctx.py --corpus night1210/memo100_digit.txt --n 12 [--url ...]
"""
import argparse
import json
import sys
import time
import urllib.request

USER_PREFIX = '<|im_start|>user\n'
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'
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


def forced(url, prompt, answer):
    payload = {
        'prompt': prompt,
        'n_predict': len(answer) + 8,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0,
        'repeat_penalty': 1.0,
        'n_probs': 1,
        'grammar': gbnf_for(answer),
        'stop': ['<|im_end|>'],
        'cache_prompt': False,
    }
    r = post(url + '/completion', payload)
    cp = r.get('completion_probabilities') or []
    # the trailing EOG token ('' text) is the terminator, not answer content: split it out
    ans = [p[0] if isinstance(p, list) else p for p in cp]
    term = 0.0
    if ans and (ans[-1].get('token') or '') == '':
        term = ans[-1]['logprob']
        ans = ans[:-1]
    if ''.join(p.get('token') or '' for p in ans) != answer:
        return None
    lps = [p['logprob'] for p in ans]
    return dict(ans_nll=-sum(lps), term_nll=-term, per_tok=[-x for x in lps])


def full(recs, k):
    p, a = recs[k]
    return USER_PREFIX + p + ASSISTANT_PREFIX + a + TURN_END


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--n', type=int, default=12)
    args = ap.parse_args()
    sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
    from corpus_model import read_corpus

    recs = read_corpus(args.corpus)
    tail = recs[-args.n:]
    t0 = time.time()
    print('%4s %-8s %9s %9s %9s %9s   %s' % (
        'k', 'gold', 'single', 'prefix', 'other', 'base_sng', 'per-token (single)'))
    agg = {'single': 0.0, 'prefix': 0.0, 'other': 0.0}
    base = {}
    try:
        for line in open(args.corpus.replace('memo100_digit', 'nll_digitbase'), encoding='utf-8'):
            r = json.loads(line)
            base[r['i']] = r
    except OSError:
        base = {}
    rows = []
    for k in range(min(args.n, len(recs))):
        p, a = recs[k]
        pre = ''.join(full(recs, j) for j in range(k))
        oth = ''.join(full(recs, j) for j in range(len(recs) - args.n, len(recs) - args.n + k))
        s = forced(args.url, USER_PREFIX + p + ASSISTANT_PREFIX, a)
        f = forced(args.url, pre + USER_PREFIX + p + ASSISTANT_PREFIX, a)
        o = forced(args.url, oth + USER_PREFIX + p + ASSISTANT_PREFIX, a) if k else s
        if s is None or f is None or o is None:
            print('%4d %-8s  (grammar mismatch, skipped)' % (k, a))
            continue
        b = base.get(k)
        bs = '%.2f' % (-b['sum_lp']) if b else '-'
        print('%4d %-8s %9.3f %9.3f %9.3f %9s   %s' % (
            k, a, s['ans_nll'], f['ans_nll'], o['ans_nll'], bs,
            ' '.join('%.2f' % x for x in s['per_tok'])), flush=True)
        for key, v in (('single', s), ('prefix', f), ('other', o)):
            agg[key] += v['ans_nll']
        rows.append(dict(k=k, gold=a, single=s, prefix=f, other=o))
    n = max(len(rows), 1)
    print('--- mean answer NLL (answer tokens only, no terminator) over %d records ---' % len(rows))
    for key in ('single', 'prefix', 'other'):
        print('  %-7s %.3f nats/record' % (key, agg[key] / n))
    print('  terminator NLL mean: single %.3f  prefix %.3f' % (
        sum(r['single']['term_nll'] for r in rows) / n, sum(r['prefix']['term_nll'] for r in rows) / n))
    print('  %.1fs' % (time.time() - t0))
    with open(args.corpus.rsplit('/', 1)[-1].replace('.txt', '') + '.probe_ctx.json', 'w', encoding='utf-8') as fo:
        json.dump(rows, fo, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
