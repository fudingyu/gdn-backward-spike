# -*- coding: utf-8 -*-
"""Split a GGML_OPT_TOKCE dump by token role.

Reads the `TOKCE iter=.. step=.. pos=.. tok=.. label=.. ce=.. argmax=..` lines written by the
training graph and assigns every *labelled position* a role from a tiny turn state machine:
  tpl          template tokens (<|im_start|>, user, assistant, newlines, user-turn <|im_end|>)
  prompt_digit digits inside the user turn (for an index-prompt corpus this is the record index)
  prompt_other other tokens inside the user turn (the question text)
  ans          tokens inside the assistant turn (the answer content)
  end_asst     the assistant-turn <|im_end|> (the terminator generation must emit)
  trunc_head   tokens before the first turn marker of a window (windows start mid-record)
and reports CE totals per record-instance, so a stream loss is accounted exactly instead of
being inferred from one number.

Usage:
  python -I tokce_report.py night1210/tokce_digit_ps.txt [--max-steps 10]
"""
import argparse
import collections
import sys

IM_START, IM_END, USER, ASSISTANT, NL = 248045, 248046, 846, 74455, 198
DIGITS = set(range(15, 25))
FIELDS = ('prompt_digit', 'prompt_other', 'ans', 'end_asst', 'tpl')
ROLES = ('tpl', 'trunc_head', 'prompt_other', 'prompt_digit', 'ans', 'end_user', 'end_asst')
GROUPS = (('window starts with this record (user_pos<=1)', lambda r: 0 <= r['user_pos'] <= 1),
          ('first complete record after a cut head (1<user_pos<=16)',
           lambda r: 1 < r['user_pos'] <= 16),
          ('later records, earlier records in context (user_pos>16)', lambda r: r['user_pos'] > 16))


def analyze(path, max_steps=0):
    """Return a dict of plain numbers (no printing), so reports can be generated from it."""
    steps = collections.OrderedDict()
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('TOKCE '):
                continue
            kv = dict(x.split('=', 1) for x in line.split()[1:])
            steps.setdefault(int(kv['step']), []).append(kv)

    role_sum, role_cnt, role_acc = (collections.Counter() for _ in range(3))
    recs = []
    step_loss = []
    n_tok_step = 0
    for si, (step, rows) in enumerate(steps.items()):
        if max_steps and si >= max_steps:
            break
        n_tok_step = len(rows)
        state, cur = None, None
        tot = 0.0
        for r in rows:
            pos, tok, lab = int(r['pos']), int(r['tok']), int(r['label'])
            ce = float(r['ce'])
            # turn state follows the INPUT tokens, so it must advance even on unlabelled
            # positions (position 0 always, and every masked prompt position under
            # GGML_OPT_MASK_PROMPT) - those lines carry no loss and are skipped afterwards
            if tok == USER:
                state = 'user'
                cur = dict(step=step, user_pos=pos, n_ans=0, **{f: 0.0 for f in FIELDS})
            elif tok == ASSISTANT:
                state = 'asst'
                if cur is None:   # user turn cut off by the window start
                    cur = dict(step=step, user_pos=-1, n_ans=0, **{f: 0.0 for f in FIELDS})
            if lab < 0:
                continue
            tot += ce
            if state is None:
                role = 'trunc_head'
            elif tok == ASSISTANT and lab == NL:
                role = 'tpl'       # the newline right after the assistant marker
            elif lab in (IM_START, USER, ASSISTANT):
                role = 'tpl'
            elif lab == IM_END:
                role = 'end_user' if state == 'user' else 'end_asst'
            elif state == 'user':
                role = 'prompt_digit' if lab in DIGITS else ('tpl' if lab == NL else 'prompt_other')
            else:
                role = 'ans'
                cur['n_ans'] += 1
            role_sum[role] += ce
            role_cnt[role] += 1
            role_acc[role] += (int(r['argmax']) == lab)
            if cur is not None and role in FIELDS:
                cur[role] += ce
            if role == 'end_asst':
                recs.append(cur)
                state, cur = None, None
        step_loss.append(tot / max(len(rows), 1))

    tot_ce = sum(role_sum.values())
    tot_n = sum(role_cnt.values())
    out = dict(n_steps=len(step_loss), tokens_per_step=n_tok_step,
               mean_ce=tot_ce / max(tot_n, 1),
               first_step_ce=step_loss[0] if step_loss else 0.0,
               last_step_ce=step_loss[-1] if step_loss else 0.0,
               roles={r: dict(count=role_cnt[r], ce=role_sum[r] / role_cnt[r],
                              share=role_sum[r] / tot_ce if tot_ce else 0.0,
                              acc=role_acc[r] / role_cnt[r])
                      for r in ROLES if role_cnt[r]},
               n_records=len(recs))
    if recs:
        mean = lambda grp, f: sum(r[f] for r in grp) / max(len(grp), 1)
        out['per_record'] = {f: mean(recs, f) for f in FIELDS}
        out['per_record']['total'] = sum(mean(recs, f) for f in FIELDS)
        out['groups'] = []
        for name, pred in GROUPS:
            grp = [r for r in recs if pred(r)]
            out['groups'].append(dict(name=name, n=len(grp), ans=mean(grp, 'ans'),
                                      end_asst=mean(grp, 'end_asst'),
                                      prompt_digit=mean(grp, 'prompt_digit'),
                                      n_ans_lt_05=sum(1 for r in grp if r['ans'] < 0.5)))
    return out


def render(a):
    lines = []
    lines.append('steps=%d  tokens/step=%d  mean CE/token=%.5f  (first %.5f, last %.5f)' % (
        a['n_steps'], a['tokens_per_step'], a['mean_ce'], a['first_step_ce'], a['last_step_ce']))
    lines.append('%-12s %7s %9s %8s %11s' % ('role', 'count', 'CE/tok', 'share', 'argmax=label'))
    for r in ROLES:
        if r in a['roles']:
            x = a['roles'][r]
            lines.append('%-12s %7d %9.4f %7.1f%% %10.1f%%' % (
                r, x['count'], x['ce'], 100.0 * x['share'], 100.0 * x['acc']))
    if a['n_records']:
        p = a['per_record']
        lines.append('record-instances: %d -> mean nats/record: total=%.3f | %s' % (
            a['n_records'], p['total'], '  '.join('%s=%.3f' % (f, p[f]) for f in FIELDS)))
        for g in a['groups']:
            if g['n']:
                lines.append('  %-60s n=%3d  ans=%.3f  end_asst=%.3f  prompt_digit=%.3f  ans<0.5nats=%d' % (
                    g['name'], g['n'], g['ans'], g['end_asst'], g['prompt_digit'], g['n_ans_lt_05']))
    return '\n'.join(lines)


def read_steps(path):
    steps = collections.OrderedDict()
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('TOKCE '):
                continue
            kv = dict(x.split('=', 1) for x in line.split()[1:])
            steps.setdefault(int(kv['step']), []).append(kv)
    return steps


def digit_rows(path):
    """Aligned 16-token records, sample = [record A | record B] (run_aligned.sh, ctx 32).

    Per dumped step, for A (a clean chat start at position 0) and B (one record of context):
    the CE of every answer digit, the terminator and the record's own index digits.
    """
    out = []
    for step, rows in read_steps(path).items():
        recs = {0: dict(ans=[], end=None, idx=[]), 1: dict(ans=[], end=None, idx=[])}
        state, which = None, None
        for r in rows:
            pos, tok, lab = int(r['pos']), int(r['tok']), int(r['label'])
            if tok == USER:                      # turn state follows the input tokens (see analyze)
                state, which = 'user', (0 if pos <= 1 else 1)
            elif tok == ASSISTANT:
                state = 'asst'
            if lab < 0:
                continue
            ce = float(r['ce'])
            if which is None:
                continue
            if state == 'user':
                if lab in DIGITS:
                    recs[which]['idx'].append(ce)
            elif state == 'asst':
                if lab == IM_END:
                    recs[which]['end'] = ce
                    state = None
                elif tok != ASSISTANT and lab != NL:
                    recs[which]['ans'].append(ce)
        out.append(dict(step=step, a=recs[0], b=recs[1]))
    return out


def render_digit_rows(path):
    lines = ['| dump | A: answer digits | A: end | A: index digits | B: answer digits | B: end | B: index digits |',
             '|---|---|---|---|---|---|---|']
    fmt = lambda xs: ' '.join('%.2f' % x for x in xs)
    for d in digit_rows(path):
        a, b = d['a'], d['b']
        lines.append('| %d | %s | %.2f | %s | %s | %s | %s |' % (
            d['step'], fmt(a['ans']), a['end'] or float('nan'), fmt(a['idx']),
            fmt(b['ans']), '%.2f' % b['end'] if b['end'] is not None else '-', fmt(b['idx'])))
    return '\n'.join(lines)


def timeline_rows(path):
    """Aligned 32-token samples, per dump: where the sample's loss sits (nats, summed).

    idx = the records' own index digits (unpredictable by content), ans = answer digits,
    end = the assistant-turn terminator, tpl = everything else. Used to see which token role
    rises when a high-lr run climbs after its minimum.
    """
    out = []
    for step, rows in read_steps(path).items():
        acc = dict(idx=0.0, ans=0.0, end=0.0, tpl=0.0)
        state = None
        for r in rows:
            tok, lab = int(r['tok']), int(r['label'])
            if tok == USER:                      # turn state follows the input tokens (see analyze)
                state = 'user'
            elif tok == ASSISTANT:
                state = 'asst'
            if lab < 0:
                continue
            ce = float(r['ce'])
            if state == 'user':
                acc['idx' if lab in DIGITS else 'tpl'] += ce
            elif state == 'asst':
                if lab == IM_END:
                    acc['end'] += ce
                    state = None
                elif tok != ASSISTANT and lab != NL:
                    acc['ans'] += ce
                else:
                    acc['tpl'] += ce
            else:
                acc['tpl'] += ce
        acc['step'] = step
        acc['total'] = acc['idx'] + acc['ans'] + acc['end'] + acc['tpl']
        out.append(acc)
    return out


def render_timeline(path, every=1):
    rows = timeline_rows(path)
    lines = ['| dump step | index digits | answer digits | terminator | template | **total (nats / 32-token sample)** |',
             '|---|---|---|---|---|---|']
    for i, a in enumerate(rows):
        if i % every:
            continue
        lines.append('| %d | %.2f | %.2f | %.2f | %.2f | **%.2f** |' % (
            a['step'], a['idx'], a['ans'], a['end'], a['tpl'], a['total']))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--max-steps', type=int, default=0)
    args = ap.parse_args()
    print(render(analyze(args.path, args.max_steps)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
