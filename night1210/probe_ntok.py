# -*- coding: utf-8 -*-
"""P0-H1a probe: explain eval_nll's n_tok (why a 3-char answer '060' comes back as 4 tokens).

For one record it prints, step by step, every forced token (id / repr(text) / logprob / rank)
and the raw top-k candidates at that step (grammar-masked), so the 13.8 vs 7.0 nats gap can be
attributed to a specific token instead of being argued about.

Usage:
  python -I probe_ntok.py --answer 060 --prompt '题0' [--adapter-digit-ps]
"""
import argparse
import json
import sys
import urllib.request

USER_PREFIX = '<|im_start|>user\n'
ASSISTANT_PREFIX = '<|im_end|>\n<|im_start|>assistant\n'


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18099')
    ap.add_argument('--prompt', default='题0')
    ap.add_argument('--answer', default='060')
    ap.add_argument('--n-probs', type=int, default=6)
    args = ap.parse_args()

    url = args.url
    print('== /tokenize variants ==')
    for txt in [args.answer, ' ' + args.answer, '\n' + args.answer]:
        r = post(url + '/tokenize', {'content': txt})
        toks = r.get('tokens') or []
        print('  %r -> %d tokens %s' % (txt, len(toks), toks))

    prompt = USER_PREFIX + args.prompt + ASSISTANT_PREFIX
    print('== prompt tokens ==')
    r = post(url + '/tokenize', {'content': prompt, 'add_special': True})
    toks = r.get('tokens') or []
    print('  prompt -> %d tokens %s' % (len(toks), toks))

    print('== forced (grammar) completion ==')
    payload = {
        'prompt': prompt,
        'n_predict': len(args.answer) + 8,
        'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'min_p': 0.0,
        'repeat_penalty': 1.0,
        'n_probs': args.n_probs,
        'grammar': gbnf_for(args.answer),
        'stop': ['<|im_end|>'],
        'cache_prompt': False,
    }
    r = post(url + '/completion', payload)
    cp = r.get('completion_probabilities') or []
    tot = 0.0
    print('  content=%r stop_type=%s n_steps=%d' % (r.get('content'), r.get('stop_type'), len(cp)))
    for i, step in enumerate(cp):
        ch = step[0] if isinstance(step, list) else step
        lp = ch.get('logprob')
        tot += lp or 0.0
        print('  step %d: tok=%s id=%s logprob=%s prob=%s rank=%s' % (
            i, repr(ch.get('tok_str') or ch.get('token')), ch.get('tok'), lp,
            ch.get('prob'), ch.get('rank')))
        if isinstance(step, list):
            for alt in step[:args.n_probs]:
                print('        alt tok=%s logprob=%s' % (
                    repr(alt.get('tok_str') or alt.get('token')), alt.get('logprob')))
    print('  sum logprob = %.4f over %d tokens -> %.4f/token' % (tot, len(cp), tot / max(len(cp), 1)))

    print('== unforced greedy continuation (what the argmax path does) ==')
    payload2 = dict(payload)
    payload2.pop('grammar', None)
    payload2['n_predict'] = 8
    r2 = post(url + '/completion', payload2)
    cp2 = r2.get('completion_probabilities') or []
    print('  content=%r stop_type=%s' % (r2.get('content'), r2.get('stop_type')))
    for i, step in enumerate(cp2):
        ch = step[0] if isinstance(step, list) else step
        print('  step %d: tok=%s logprob=%s' % (
            i, repr(ch.get('tok_str') or ch.get('token')), ch.get('logprob')))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
