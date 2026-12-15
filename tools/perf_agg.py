#!/usr/bin/env python3
"""Aggregate GGML_VK_PERF_NODES dumps into a steady-state attribution table.

Input format (one file, from GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_NODES=<file>):

    G <graph_idx> <n_nodes>
    N <idx> <OP> <ne0> <ne1> <ne2> <ne3> <src0_type> <name> <us>

Usage:
    python -I tools/perf_agg.py p0probe.nodes.txt [--skip-graphs N] [--step-wall S]

--skip-graphs  graphs 0..N-1 are dropped (graph 0 is the measure graph, graph 1
               still pays shader compilation / pipeline selection on first use).
--step-wall    optional per-step wall clock in seconds; if given, prints the
               host/sync gap = step_wall - GPU busy.
"""
import argparse
import collections
import sys


def parse(path):
    graphs = {}          # idx -> list of (op, dims, dtype, name, us)
    order = []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("G "):
                p = line.split()
                cur = int(p[1])
                graphs[cur] = []
                order.append(cur)
            elif line.startswith("N ") and cur is not None:
                p = line.split()
                # N idx OP ne0 ne1 ne2 ne3 dtype name us   (name may contain spaces)
                if len(p) < 9:
                    continue
                try:
                    dims = tuple(int(x) for x in p[3:7])
                    us = float(p[-1])
                except ValueError:
                    continue
                graphs[cur].append((p[2], dims, p[7], " ".join(p[8:-1]), us))
    return graphs, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--skip-graphs", type=int, default=2)
    ap.add_argument("--step-wall", type=float, default=None)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    graphs, order = parse(args.dump)
    if not order:
        sys.exit("no graphs parsed")

    print("== graphs ==")
    print(f"{'g':>3} {'nodes':>6} {'GPU busy ms':>12} {'nodes/ms':>9}")
    for g in order:
        nodes = graphs[g]
        tot = sum(n[4] for n in nodes) / 1000.0
        print(f"{g:>3} {len(nodes):>6} {tot:>12.1f} {len(nodes)/max(tot,1e-9):>9.2f}")

    steady = [g for g in order if g >= args.skip_graphs]
    if not steady:
        sys.exit(f"no graph >= {args.skip_graphs}")
    print(f"\nsteady set = graphs {steady[0]}..{steady[-1]} ({len(steady)} graphs), "
          f"dropped {len(order)-len(steady)} warmup graphs")

    # ---- per-graph GPU busy ----
    busy = [sum(n[4] for n in graphs[g]) / 1000.0 for g in steady]
    nn = [len(graphs[g]) for g in steady]
    mean_busy = sum(busy) / len(busy)
    print(f"\n== GPU busy per graph ==")
    print(f"nodes/graph = {sum(nn)/len(nn):.0f}")
    print(f"busy = {mean_busy:.1f} ms  (min {min(busy):.1f} / max {max(busy):.1f}, "
          f"spread {(max(busy)-min(busy))/mean_busy*100:.1f}%)")
    print(f"per node = {mean_busy*1000.0/(sum(nn)/len(nn)):.1f} us")

    if args.step_wall:
        gap = args.step_wall * 1000.0 - mean_busy
        print(f"step wall = {args.step_wall*1000.0:.0f} ms -> host/sync gap = {gap:.0f} ms "
              f"({gap/(args.step_wall*1000.0)*100:.1f}% of step)")

    # ---- aggregate by op ----
    by_op = collections.Counter()
    cnt_op = collections.Counter()
    for g in steady:
        for op, dims, dt, name, us in graphs[g]:
            by_op[op] += us
            cnt_op[op] += 1
    n = len(steady)
    print(f"\n== by op (per graph, ms) ==")
    print(f"{'op':<22} {'n/graph':>8} {'ms/graph':>10} {'us/op':>8} {'% busy':>7}")
    for op, tot in by_op.most_common():
        per = tot / n / 1000.0
        print(f"{op:<22} {cnt_op[op]/n:>8.0f} {per:>10.2f} {tot/cnt_op[op]:>8.1f} "
              f"{per/mean_busy*100:>6.1f}%")

    # ---- aggregate by (op, dims, dtype) ----
    by_sig = collections.Counter()
    cnt_sig = collections.Counter()
    for g in steady:
        for op, dims, dt, name, us in graphs[g]:
            key = (op, dims, dt)
            by_sig[key] += us
            cnt_sig[key] += 1
    print(f"\n== top {args.top} (op, shape) (per graph) ==")
    print(f"{'op':<20} {'shape':<26} {'dtype':<5} {'n/g':>5} {'ms/g':>9} {'us/op':>8} {'%':>6}")
    for key, tot in by_sig.most_common(args.top):
        op, dims, dt = key
        per = tot / n / 1000.0
        shp = "x".join(str(d) for d in dims)
        print(f"{op:<20} {shp:<26} {dt:<5} {cnt_sig[key]/n:>5.0f} {per:>9.2f} "
              f"{tot/cnt_sig[key]:>8.1f} {per/mean_busy*100:>5.1f}%")

    # ---- aggregate by tensor name (normalised digits) ----
    import re
    by_name = collections.Counter()
    cnt_name = collections.Counter()
    for g in steady:
        for op, dims, dt, name, us in graphs[g]:
            key = re.sub(r"\d+", "N", name)[:60]
            by_name[key] += us
            cnt_name[key] += 1
    print(f"\n== top {args.top} tensor names (per graph) ==")
    print(f"{'name':<62} {'n/g':>5} {'ms/g':>9} {'%':>6}")
    for key, tot in by_name.most_common(args.top):
        per = tot / n / 1000.0
        print(f"{key:<62} {cnt_name[key]/n:>5.0f} {per:>9.2f} {per/mean_busy*100:>5.1f}%")


if __name__ == "__main__":
    main()
