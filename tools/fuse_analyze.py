#!/usr/bin/env python3
"""Dependency-aware elementwise fusion analysis over a GGML_VK_PERF_NODES dump.

Reads the N lines (idx, op, dims, dtype, name, us) and the D lines
(idx, dst_ptr, src0_ptr, src1_ptr, src2_ptr) emitted by the Vulkan backend.

An edge A -> B exists when B->src[k] == A's output tensor pointer (== A's own pointer).

Reports, for the steady graphs:
  * traffic per op (GiB) and effective DRAM bandwidth, assuming every operand is a full
    same-shape tensor unless it is a broadcast (dims smaller in some axis)
  * chains of elementwise ops where each op's input is the previous op's output and all
    shapes match: the fusion candidate set, with the traffic that fusion would save
  * per-shape totals for the un-fusable remainder (the real kernel-optimization target)

Usage: python -I tools/fuse_analyze.py nodes_dep.txt [--skip 2] [--graph N]
"""
import argparse
import collections
import sys

EW = {
    "ADD", "SUB", "MUL", "DIV", "ACC", "SCALE", "UNARY", "SQR", "SQRT", "SIN", "COS",
    "LOG", "CLAMP", "GLU", "SILU_BACK", "RMS_NORM_BACK", "SOFT_MAX_BACK", "SET",
    "PAD", "TRI", "DIAG", "CUMSUM", "ROPE_BACK", "FILL", "CPY", "SUM_ROWS",
}
# ops that write their output but are reductions/layout, not elementwise chains
NOT_EW = {"CONT", "MUL_MAT", "OUT_PROD", "REPEAT_BACK", "REPEAT", "GET_ROWS", "GET_ROWS_BACK",
          "CONCAT", "SOLVE_TRI", "SSM_CONV", "SSM_CONV_BACK", "CROSS_ENTROPY_LOSS",
          "CROSS_ENTROPY_LOSS_BACK", "OPT_STEP_ADAMW", "ARGMAX", "COUNT_EQUAL", "RMS_NORM"}

TSIZE = {"f32": 4, "f16": 2, "bf16": 2, "i32": 4, "i64": 8, "f64": 8}


def parse(path):
    nodes = {}      # graph -> {idx: dict}
    deps = {}       # graph -> {idx: (dst, s0, s1, s2)}
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("G "):
                cur = int(line.split()[1])
                nodes[cur] = {}
                deps[cur] = {}
            elif line.startswith("N ") and cur is not None:
                p = line.split()
                if len(p) < 9:
                    continue
                try:
                    dims = tuple(int(x) for x in p[3:7])
                    us = float(p[-1])
                except ValueError:
                    continue
                nodes[cur][int(p[1])] = {"op": p[2], "dims": dims, "dt": p[7],
                                         "name": " ".join(p[8:-1]), "us": us}
            elif line.startswith("D ") and cur is not None:
                p = line.split()
                if len(p) >= 6:
                    deps[cur][int(p[1])] = (p[2], p[3], p[4], p[5])
    return nodes, deps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--graph", type=int, default=None)
    a = ap.parse_args()

    nodes, deps = parse(a.dump)
    steady = [g for g in sorted(nodes) if g >= a.skip]
    if a.graph is not None:
        steady = [a.graph]
    g = steady[-1]
    N, D = nodes[g], deps[g]

    # output pointer -> node idx
    out2idx = {D[i][0]: i for i in D}
    # dep edges: for each node, which earlier node produced each src
    prod = {}
    for i in D:
        ps = []
        for ptr in D[i][1:4]:
            ps.append(out2idx.get(ptr))
        prod[i] = ps

    sz = lambda dt: TSIZE.get(dt, 4)

    def nbytes(i):
        n = 1
        for d in N[i]["dims"]:
            n *= d
        return n * sz(N[i]["dt"])

    # ---- traffic accounting: every distinct full-size operand is read once, output written
    ew = [i for i in N if N[i]["op"] in EW]
    def traffic(i, out_bytes=None):
        b = nbytes(i)
        ins = 0
        for ptr in D[i][1:4]:
            if ptr and ptr != "0000000000000000":
                ins += 1
        # a broadcast second operand (e.g. [1,C,1,1]) is not full size; approximate by
        # counting it as 1/8 of the output unless it is the only input
        rb = b * max(ins, 1) + b
        return rb

    tot_tr = sum(traffic(i) for i in ew)
    busy = sum(N[i]["us"] for i in N) / 1000.0
    ew_us = sum(N[i]["us"] for i in ew) / 1000.0
    print(f"graph {g}: {len(N)} nodes, GPU busy {busy:.1f} ms")
    print(f"elementwise: {len(ew)} nodes, {ew_us:.1f} ms ({ew_us/busy*100:.0f}% of busy), "
          f"traffic ~{tot_tr/2**30:.2f} GiB -> {tot_tr/(ew_us/1000)/1e9:.1f} GB/s")

    # ---- find chains: consecutive in graph order AND dependent AND same shape
    chains = []
    i = 0
    order = sorted(N)
    pos = {idx: k for k, idx in enumerate(order)}
    while i < len(order):
        cur = order[i]
        if N[cur]["op"] not in EW:
            i += 1
            continue
        chain = [cur]
        j = i + 1
        while j < len(order):
            nxt = order[j]
            if N[nxt]["op"] not in EW:
                break
            same_shape = N[nxt]["dims"] == N[cur]["dims"] and N[nxt]["dt"] == N[cur]["dt"]
            uses_prev = cur in prod.get(nxt, [])
            if not (same_shape and uses_prev):
                break
            chain.append(nxt)
            cur = nxt
            j += 1
        chains.append(chain)
        i = j

    fus = [c for c in chains if len(c) >= 2]
    saved = 0
    for c in fus:
        # fusing k dependent same-shape ops saves (k-1) intermediate round trips:
        # each intermediate would otherwise be written then read back
        for k in range(1, len(c)):
            saved += nbytes(c[k]) * 2
    print(f"\ndependent same-shape chains: {len(chains)} runs, {len(fus)} with >=2 ops "
          f"({sum(len(c) for c in fus)} nodes)")
    gbs = tot_tr/(ew_us/1000)/1e9
    # bytes/ms of the measured elementwise throughput; saved bytes / that = saved ms
    bytes_per_ms = tot_tr/ew_us
    saved_ms = saved/bytes_per_ms
    print(f"fusion would save ~{saved/2**20:.1f} MiB/step = {saved/2**30:.3f} GiB "
          f"({saved/max(tot_tr,1)*100:.1f}% of elementwise traffic)")
    print(f"  at the measured {gbs:.0f} GB/s -> {saved_ms:.1f} ms/step "
          f"({saved_ms/max(ew_us,1e-9)*100:.1f}% of elementwise time)")
    hist = collections.Counter(len(c) for c in fus)
    print(f"  chain length histogram: {dict(sorted(hist.items()))}")
    print("\n  longest chains:")
    for c in sorted(fus, key=len, reverse=True)[:8]:
        ms = sum(N[k]["us"] for k in c) / 1000
        ops = " ".join(N[k]["op"] for k in c)
        print(f"    len={len(c)} shape={N[c[0]]['dims']} {N[c[0]]['dt']} {ms:6.2f} ms  {ops}")
        print(f"       {' | '.join(N[k]['name'][:16] for k in c)}")

    # ---- what remains: per-shape cost, the real kernel target
    infus = {k for c in fus for k in c}
    rest = [i for i in ew if i not in infus]
    by = collections.Counter()
    cnt = collections.Counter()
    for i in rest:
        by[N[i]["dims"]] += N[i]["us"]
        cnt[N[i]["dims"]] += 1
    print(f"\n  remainder (not in a >=2 chain): {len(rest)} nodes, "
          f"{sum(N[i]['us'] for i in rest)/1000:.1f} ms")
    print(f"  {'shape':>26} {'n':>5} {'ms':>8} {'total MiB':>10} {'GB/s':>7}")
    for d, us in by.most_common(10):
        sel = [i for i in rest if N[i]["dims"] == d]
        tb = sum(traffic(i) for i in sel)
        print(f"  {str(d):>26} {cnt[d]:>5} {us/1000:>8.1f} {tb/2**20:>10.1f} "
              f"{tb/(us/1e6)/1e9:>7.1f}")


if __name__ == "__main__":
    main()
