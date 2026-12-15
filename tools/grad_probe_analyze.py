#!/usr/bin/env python3
"""Analyze OPT_GRAD lines: locate the first NaN / magnitude blow-up in parameter gradients and
AdamW momenta.

Usage: python grad_probe_analyze.py <log> [--top N]
"""
import re
import sys
from collections import defaultdict

RE = re.compile(
    r"OPT_GRAD iter=(\d+) name=(\S+)\|(\w+) type=(\S+) ne=(\d+) keep=(\d) "
    r"min=(\S+) max=(\S+) absmax=(\S+) mean=(\S+) nan=(\d+) sampled=(\d+)"
)


def main():
    path = sys.argv[1]
    top_n = 12
    if "--top" in sys.argv:
        top_n = int(sys.argv[sys.argv.index("--top") + 1])

    data = defaultdict(dict)   # (param, kind) -> iter -> (absmax, nan, sampled)
    iters = set()
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = RE.search(line)
            if not m:
                continue
            it = int(m.group(1))
            key = (m.group(2), m.group(3))
            data[key][it] = (float(m.group(9)), int(m.group(11)), int(m.group(12)))
            iters.add(it)

    if not iters:
        print("no OPT_GRAD lines found")
        return

    it_sorted = sorted(iters)
    print(f"iters: {it_sorted[0]}..{it_sorted[-1]} ({len(it_sorted)}), series: {len(data)}\n")

    # first NaN per series
    first_nan = []
    for (p, k), s in data.items():
        for it in sorted(s):
            a, nan, smp = s[it]
            if nan > 0:
                first_nan.append((it, p, k, nan, smp, a))
                break
    print("== first NaN per (param, kind) ==")
    if first_nan:
        for it, p, k, nan, smp, a in sorted(first_nan)[:30]:
            print(f"  iter {it:4d}  {k:3s} nan={nan:5d}/{smp:5d} absmax={a:10.4g}  {p}")
    else:
        print("  (no NaN in any gradient/momentum)")

    # per-iter summary
    print("\n== per-iter global summary ==")
    for it in it_sorted:
        vals = [(s[it][0], p, k, s[it][1], s[it][2]) for (p, k), s in data.items() if it in s]
        finite = [(a, p, k) for a, p, k, nan, smp in vals if nan == 0 or smp > 0]
        g = max(finite, default=(float("nan"), "", ""))
        n_nan = sum(1 for a, p, k, nan, smp in vals if nan > 0 and smp == 0)
        show = it in (it_sorted[0], it_sorted[-1]) or it % 10 == 0 or n_nan > 0
        if first_nan and it >= min(f[0] for f in first_nan) - 15:
            show = True
        if show:
            print(f"  iter {it:4d}  gmax={g[0]:10.4g} at {g[1]}|{g[2]:3s} n_nan={n_nan:3d}/{len(vals):3d}")

    # window around first nan: top series
    if first_nan:
        it0 = min(f[0] for f in first_nan)
        print(f"\n== top {top_n} gradient/momentum magnitudes just before first NaN (iter {it0-3}..{it0}) ==")
        for it in range(max(it_sorted[0], it0 - 3), it0 + 1):
            vals = sorted(((s[it][0], p, k, s[it][1], s[it][2]) for (p, k), s in data.items() if it in s),
                          reverse=True)
            print(f"  iter {it}:")
            for a, p, k, nan, smp in vals[:top_n]:
                tag = "NaN" if (nan > 0 and smp == 0) else f"{a:.4g}"
                print(f"    {tag:>10s}  {p}|{k}")

    # peak table
    print("\n== largest gradient/momentum peaks (finite) ==")
    peaks = []
    for (p, k), s in data.items():
        best = (-1.0, None)
        for it, (a, nan, smp) in s.items():
            if (nan == 0 or smp > 0) and a > best[0]:
                best = (a, it)
        if best[1] is not None:
            peaks.append((best[0], p, k, best[1]))
    for a, p, k, it in sorted(peaks, reverse=True)[:20]:
        print(f"  peak={a:10.4g} @iter {it:4d}  {p}|{k}")


if __name__ == "__main__":
    main()
