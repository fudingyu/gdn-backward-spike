#!/usr/bin/env python3
"""Parse OPT_NODE probe lines and locate where activation magnitudes blow up.

Usage: python node_probe_analyze.py <log> [--top N] [--iters i0,i1,...]

Produces:
  1. loss / logits range per iteration (from OPT_PROBE lines)
  2. per-iteration top-N nodes by absmax (only iterations where the global absmax is large,
     plus the first and last iteration)
  3. "first crossing" of absmax thresholds 10 / 100 / 1e3 / 1e4 / 3e4 per node
  4. per-prefix (l_out, attn_norm, ffn_out, ...) layer profile at selected iterations
"""
import re
import sys
from collections import defaultdict

NODE_RE = re.compile(
    r"OPT_NODE iter=(\d+) name=(\S+) type=(\S+) ne=(\d+) min=(\S+) max=(\S+) "
    r"absmax=(\S+) mean=(\S+) nan=(\d+) sampled=(\d+)"
)
SKIP_RE = re.compile(r"OPT_NODE iter=(\d+) name=(\S+) (skipped=\S+)")
LOGIT_RE = re.compile(
    r"OPT_PROBE iter=(\d+) loss=(\S+) logits\[min=(\S+) max=(\S+) mean=(\S+) nan=(\d+) "
)
LAYER_RE = re.compile(r"^(.*?)-(\d+)$")


def main():
    path = sys.argv[1]
    top_n = 10
    only_iters = None
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--top":
            top_n = int(args[i + 1]); i += 2
        elif args[i] == "--iters":
            only_iters = {int(x) for x in args[i + 1].split(",")}; i += 2
        else:
            i += 1

    # node -> iter -> absmax; also track min/max/nan
    data = defaultdict(dict)
    nan = defaultdict(dict)
    logits = {}
    skipped = []
    iters = set()

    with open(path, "r", errors="replace") as f:
        for line in f:
            m = NODE_RE.search(line)
            if m:
                it = int(m.group(1))
                name = m.group(2)
                data[name][it] = float(m.group(7))
                nan[name][it] = int(m.group(9))
                iters.add(it)
                continue
            m = SKIP_RE.search(line)
            if m:
                skipped.append((int(m.group(1)), m.group(2), m.group(3)))
                continue
            m = LOGIT_RE.search(line)
            if m:
                it = int(m.group(1))
                logits[it] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(6)))
                iters.add(it)

    if not iters:
        print("no OPT_NODE / OPT_PROBE lines found")
        return

    it_sorted = sorted(iters)
    print(f"iters: {it_sorted[0]}..{it_sorted[-1]}  ({len(it_sorted)} probed)")
    print(f"nodes: {len(data)}  skipped-lines: {len(skipped)}")

    # ---------- 1. logits / global max per iteration ----------
    print("\n== per-iteration logits and global activation absmax ==")
    rows = []
    for it in it_sorted:
        g = max((v[it] for v in data.values() if it in v), default=float("nan"))
        gname = max(((v[it], n) for n, v in data.items() if it in v), default=(float("nan"), ""))[1]
        lp = logits.get(it)
        rows.append((it, g, gname, lp))
    # print all if few, else a condensed set: every step until global > 1e3, then every 5
    shown = 0
    for it, g, gname, lp in rows:
        show = len(rows) <= 60 or it in (it_sorted[0], it_sorted[-1])
        if not show and g > 1e3:
            show = all(abs(r[0] - it) > 3 for r in rows[:shown]) if False else True
        lp_s = ""
        if lp:
            lp_s = f" loss={lp[0]:.6g} logit[min={lp[1]:.6g} max={lp[2]:.6g} nan={lp[3]}]"
        if show:
            print(f"iter {it:4d}  gmax={g:12.4g}  at {gname}{lp_s}")
            shown += 1

    # ---------- 2. top-N nodes at selected iterations ----------
    def top_at(it, n):
        vals = sorted(((v[it], name) for name, v in data.items() if it in v), reverse=True)
        return vals[:n]

    sel = set()
    # first, last, and iterations where global max jumps to > 1e3 / 1e4 / 3e4
    for thr in (1e3, 1e4, 3e4):
        for it, g, _, _ in rows:
            if g > thr:
                sel.add(it)
                break
    sel.add(it_sorted[0])
    sel.add(it_sorted[-1])
    # last iter before logits saturation
    sat = [it for it, v in logits.items() if v[2] <= -60000 or v[3] > 0]
    if sat:
        sel.add(max(it_sorted[0], min(sat) - 1))
        sel.add(min(sat))
    if only_iters:
        sel = set(only_iters)

    for it in sorted(sel):
        print(f"\n== top {top_n} nodes at iter {it} ==")
        for v, name in top_at(it, top_n):
            print(f"  {v:12.4g}  {name}")

    # ---------- 3. first crossing per node ----------
    print("\n== first iteration where each node crosses a threshold (only nodes that do) ==")
    thrs = [10.0, 100.0, 1e3, 1e4, 3e4]
    cross = defaultdict(list)
    for name, series in data.items():
        for thr in thrs:
            for it in sorted(series):
                if series[it] > thr:
                    cross[thr].append((it, series[it], name))
                    break
    for thr in thrs:
        items = sorted(cross[thr])[:12]
        print(f"  > {thr:g}:")
        for it, v, name in items:
            print(f"    iter {it:4d}  {v:12.4g}  {name}")
        if not items:
            print("    (none)")

    # ---------- 4. per-node peak ----------
    print("\n== nodes with the largest peak absmax ==")
    peaks = []
    for name, series in data.items():
        it, v = max(series.items(), key=lambda kv: kv[1])
        peaks.append((v, name, it, series.get(it_sorted[0], float("nan"))))
    for v, name, it, first in sorted(peaks, reverse=True)[:20]:
        print(f"  peak={v:12.4g} @iter {it:4d}  first={first:12.4g}  {name}")

    # ---------- 5. layer profile ----------
    # choose the last iteration before the first >1e4 crossing (or the last iter)
    pivot = it_sorted[-1]
    for it, g, _, _ in rows:
        if g > 1e4:
            pivot = it
            break
    print(f"\n== per-prefix layer profile at iter {pivot} ==")
    groups = defaultdict(dict)  # prefix -> layer -> absmax
    for name, series in data.items():
        m = LAYER_RE.match(name)
        if not m or pivot not in series:
            continue
        groups[m.group(1)][int(m.group(2))] = series[pivot]
    for prefix in sorted(groups):
        layers = groups[prefix]
        vals = " ".join(f"{l}:{layers[l]:.3g}" for l in sorted(layers))
        print(f"  {prefix:20s} {vals}")


if __name__ == "__main__":
    main()
