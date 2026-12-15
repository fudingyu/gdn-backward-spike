# -*- coding: utf-8 -*-
"""n = 2 discrimination read-out from a TOKCE dump.

The n = 2 ladder (题00 -> 060, 题01 -> 066) differs in ONE place: the third answer digit, which
depends on the record's own index. Everything else in the sample is constant or copyable from the
record before it, so that single number is the whole "did it read the prompt" measurement.

Per dump, for the record at position 0 (A = clean start, the deployment condition) and the record
after it (B = one record of context):
  index digit = the second digit of 题NN (token at pos 5 / 21)
  third digit = the CE of predicting the token at pos 13 / 29 (label of pos 12 / 28)
ln 2 = 0.693 nats is a coin flip; the answer alphabet is the 10 digits, so blind guessing is ln 10.
"""
import collections
import re
import sys

CE = re.compile(r'TOKCE iter=(\d+) step=(\d+) pos=(\d+) tok=(-?\d+) label=(-?\d+) ce=(\S+) argmax=(-?\d+)')


def rows(path):
    """[(iter, A_index, A_label, A_ce, A_argmax, B_index, B_label, B_ce, B_argmax)], digits as ints."""
    dump = collections.defaultdict(dict)
    try:
        f = open(path, encoding='utf-8', errors='replace')
    except OSError:
        return []
    with f:
        for line in f:
            m = CE.match(line)
            if not m:
                continue
            dump[int(m.group(1))][int(m.group(3))] = (m.group(4), m.group(5), m.group(6), m.group(7))
    out = []
    for it in sorted(dump):
        r = dump[it]
        if len(r) < 32:
            continue
        a, a_lab, b, b_lab = r[5], r[12], r[21], r[28]
        out.append((it, int(a[0]) - 15, int(a_lab[1]) - 15, a_lab[2], int(a_lab[3]) - 15,
                    int(b[0]) - 15, int(b_lab[1]) - 15, b_lab[2], int(b_lab[3]) - 15))
    return out


def num(x):
    try:
        return float(x)
    except ValueError:
        return float('nan')


def summary(path):
    """how many clean-start dumps had the right third digit, over the dumps that are still finite"""
    rs = rows(path)
    fin = [r for r in rs if r[3] != 'nan']
    ok = [r for r in fin if r[2] == r[4] and num(r[3]) < 0.693]
    return dict(n=len(rs), n_finite=len(fin), n_ok=len(ok), min_ce=min((num(r[3]) for r in fin), default=float('nan')))


def render(path, every=1):
    rs = rows(path)
    if not rs:
        return '(no dump)'
    L = ['| dump | 步数 | A 题号末位 | A 第3位应为 | A 第3位 NLL | A argmax | B 题号末位 | B 第3位应为 | B 第3位 NLL | B argmax |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(rs):
        if i % every:
            continue
        ce = lambda x: x if x == 'nan' else '%.3f' % float(x)   # noqa: E731
        L.append('| %d | %d | %d | %d | %s | %s | %d | %d | %s | %s |' % (
            i + 1, r[0] - 1, r[1], r[2], ce(r[3]), '✓' if r[4] == r[2] else '%d' % r[4],
            r[5], r[6], ce(r[7]), '✓' if r[8] == r[6] else '%d' % r[8]))
    s = summary(path)
    L.append('')
    L.append('A（干净开头）第 3 位答对且 NLL < 0.693 的 dump：%d / %d（有限值 %d 个）；最小 NLL %.3f。'
             % (s['n_ok'], s['n'], s['n_finite'], s['min_ce']))
    return '\n'.join(L)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    print(render(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1))
