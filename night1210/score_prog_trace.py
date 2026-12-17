# -*- coding: utf-8 -*-
"""Dual-metric scorer for trace-supervised prog sng_*.json outputs (Round 30b).

Reports:
  1. full_trace_exact   : gen == gold (every intermediate state snapshot + final JSON exact)
  2. final_value_exact  : final JSON after '; ' matches gold final JSON (directly comparable to 30a)
  3. breakdown          : both_right, trace_wrong_val_right, trace_right_val_wrong, parse_fail

Usage:
  python -I night1210/score_prog_trace.py night1210/sng_<tag>.json
"""
import collections
import json
import re
import sys

VAL_RE = re.compile(r'\{"value":\s*-?\d+\}')


def extract_final(s):
    if not s:
        return None
    if ';' in s:
        tail = s.rsplit(';', 1)[1].strip()
        m = VAL_RE.search(tail)
        return m.group(0) if m else None
    m = VAL_RE.search(s)
    return m.group(0) if m else None


def extract_trace(s):
    if not s or ';' not in s:
        return None
    return s.split(';', 1)[0].strip()


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -I score_prog_trace.py <sng_file.json>')
    path = sys.argv[1]
    data = json.load(open(path, encoding='utf-8'))
    rows = data.get('rows') or []
    n = len(rows)

    full_ok = 0
    val_ok = 0
    trace_ok = 0
    both_ok = 0
    tr_bad_val_ok = 0
    tr_ok_val_bad = 0
    parse_fail = 0
    val_outs = collections.Counter()
    gold_vals = []

    for r in rows:
        gold = r.get('gold') or ''
        gen = r.get('gen') or ''
        g_val = extract_final(gold)
        p_val = extract_final(gen)
        g_tr = extract_trace(gold)
        p_tr = extract_trace(gen)
        gold_vals.append(g_val)
        if p_val is not None:
            val_outs[p_val] += 1
        else:
            parse_fail += 1

        is_full = (gen == gold)
        is_val = (p_val is not None and p_val == g_val)
        is_tr = (p_tr is not None and g_tr is not None and p_tr == g_tr)

        full_ok += int(is_full)
        val_ok += int(is_val)
        trace_ok += int(is_tr)
        if is_tr and is_val:
            both_ok += 1
        elif (not is_tr) and is_val:
            tr_bad_val_ok += 1
        elif is_tr and (not is_val):
            tr_ok_val_bad += 1

    modal_val, modal_cnt = val_outs.most_common(1)[0] if val_outs else ('', 0)
    const_base = sum(1 for gv in gold_vals if gv == modal_val)

    print('== trace score: %s (n=%d) ==' % (path, n))
    print('  full_trace_exact      %3d / %3d  (%.1f%%)' % (full_ok, n, 100.0 * full_ok / max(n, 1)))
    print('  final_value_exact     %3d / %3d  (%.1f%%)' % (val_ok, n, 100.0 * val_ok / max(n, 1)))
    print('  trace_only_exact      %3d / %3d  (%.1f%%)' % (trace_ok, n, 100.0 * trace_ok / max(n, 1)))
    print('  constant_baseline     %3d / %3d  (modal %r x%d)' % (const_base, n, modal_val, modal_cnt))
    print('  breakdown             both=%d  trace_bad_val_ok=%d  trace_ok_val_bad=%d  parse_fail=%d' % (
        both_ok, tr_bad_val_ok, tr_ok_val_bad, parse_fail))


if __name__ == '__main__':
    main()
