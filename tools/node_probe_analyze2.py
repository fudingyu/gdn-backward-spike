#!/usr/bin/env python3
"""Locate the first activation magnitude blow-up from OPT_NODE probe logs.

Usage: python node_probe_analyze.py <log> [--top N]

The probe log has one OPT_NODE line per probed tensor per probe step:
  OPT_NODE iter=<n> name=<name> type=<t> ne=<n> keep=<0/1> min=.. max=.. absmax=.. mean=.. nan=.. sampled=..
and OPT_PROBE lines with the logits range (post-increment iter, may repeat).
"""
import re
import sys
from collections import defaultdict

NODE_RE = re.compile(
    r"OPT_NODE iter=(\d+) name=(\S+) type=(\S+) ne=(\d+) keep=(\d) "
    r"min=(\S+) max=(\S+) absmax=(\S+) mean=(\S+) nan=(\d+) sampled=(\d+)"
)
LOGIT_RE = re.compile(
    r"OPT_PROBE iter=(\d+) loss=(\S+) logits\[min=(\S+) max=(\S+) mean=(\S+) nan=(\d+)"
)
LAYER_RE = re.compile(r"^(.*?)-(\d+)$")


def main():
    path = sys.argv[1]
    top_n = 8
    if "--top" in sys.argv:
        top_n = int(sys.argv[sys.argv.index("--top") + 1])

    series = defaultdict(dict)   # name -> iter -> (absmax, nan, sampled)
    logits = defaultdict(list)   # iter -> list of (loss, min, max, nan)
    iters = set()

    with open(path, "r", errors="replace") as f:
        for line in f:
            m = NODE_RE.search(line)
            if m:
                it = int(m.group(1))
                name = m.group(2)
                v = float(m.group(8))
                nan = int(m.group(10))
                sampled = int(m.group(11))
                series[name][it] = (v, nan, sampled)
                iters.add(it)
                continue
            m = LOGIT_RE.search(line)
            if m:
                it = int(m.group(1))
                logits[it].append((float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(6))))
                iters.add(it)

    if not iters:
        print("no OPT_NODE / OPT_PROBE lines found")
        return

    it_sorted = sorted(iters)

    def summary(it):
        vals = [(v[0], n, v[1], v[2]) for n, s in series.items() if it in s for v in [s[it]]]
        valid = [(a, n) for a, n, nan, smp in vals if nan == 0 or smp > 0]
        g = max(valid, default=(float("nan"), ""))
        n_nan = sum(1 for a, n, nan, smp in vals if nan > 0 and smp == 0)
        return g, n_nan, len(vals)

    print(f"iters: {it_sorted[0]}..{it_sorted[-1]}  ({len(it_sorted)} probe steps), nodes: {len(series)}\n")

    # 1. first NaN per node
    first_nan = []
    for name, s in series.items():
        for it in sorted(s):
            a, nan, smp = s[it]
            if nan > 0:
                first_nan.append((it, name, nan, smp, a))
                break
    print("== first NaN per node (top 20 earliest) ==")
    if first_nan:
        for it, name, nan, smp, a in sorted(first_nan)[:20]:
            print(f"  iter {it:4d}  nan={nan:5d} sampled={smp:5d} absmax={a:10.4g}  {name}")
    else:
        print("  (no NaN in any probed node)")

    # 2. condensed per-iter global summary: all iters with any NaN, plus every 10th, plus last
    print("\n== per-iter global summary (gmax = max finite absmax; n_nan = all-NaN nodes) ==")
    nan_iters = sorted({it for it, *_ in first_nan})
    shown = set()
    for it in it_sorted:
        (g, gname), n_nan, n_total = summary(it)
        show = it in (it_sorted[0], it_sorted[-1]) or (it % 10 == 0)
        if nan_iters and nan_iters[0] - 20 <= it <= nan_iters[0] + 4:
            show = True
        if n_nan > 0:
            show = True
        if not show or it in shown:
            continue
        shown.add(it)
        lp = logits.get(it)
        lps = ""
        if lp:
            loss, lmin, lmax, lnan = lp[-1]
            lps = f"  loss={loss:.5g} logits[max={lmax:.5g} nan={lnan}]"
        print(f"  iter {it:4d}  gmax={g:10.4g} at {gname:24s} n_nan={n_nan:3d}/{n_total:3d}{lps}")

    # 3. window around the first NaN
    if first_nan:
        it0 = min(it for it, *_ in first_nan)
        lo, hi = max(it_sorted[0], it0 - 10), min(it_sorted[-1], it0 + 2)
        print(f"\n== top {top_n} nodes just before the first NaN (iter {lo}..{hi}) ==")
        for it in range(lo, hi + 1):
            if it not in iters:
                continue
            vals = sorted(((s[it][0], n, s[it][1], s[it][2]) for n, s in series.items() if it in s),
                          reverse=True)
            print(f"  iter {it}:")
            for a, name, nan, smp in vals[:top_n]:
                tag = "NaN" if (nan > 0 and smp == 0) else f"{a:.4g}"
                print(f"    {tag:>10s}  {name}")

    # 4. peaks
    print("\n== nodes with the largest peak finite absmax ==")
    peaks = []
    for name, s in series.items():
        best = (-1.0, None)
        for it, (a, nan, smp) in s.items():
            if nan == 0 or smp > 0:
                if a > best[0]:
                    best = (a, it)
        if best[1] is not None:
            peaks.append((best[0], name, best[1]))
    for a, name, it in sorted(peaks, reverse=True)[:15]:
        print(f"  peak={a:10.4g} @iter {it:4d}  {name}")

    # 5. per-prefix profile at the last iter with any finite data
    pivot = None
    for it in reversed(it_sorted):
        (g, _), n_nan, n_total = summary(it)
        if n_nan < n_total:
            pivot = it
            break
    if pivot is not None:
        print(f"\n== per-prefix layer profile at iter {pivot} (finite values only) ==")
        groups = defaultdict(dict)
        for name, s in series.items():
            m = LAYER_RE.match(name)
            if not m or pivot not in s:
                continue
            a, nan, smp = s[pivot]
            groups[m.group(1)][int(m.group(2))] = a if (nan == 0 or smp > 0) else float("nan")
        for prefix in sorted(groups):
            parts = " ".join(f"{l}:{groups[prefix][l]:.3g}" for l in sorted(groups[prefix]))
            print(f"  {prefix:22s} {parts}")


if __name__ == "__main__":
    main()
