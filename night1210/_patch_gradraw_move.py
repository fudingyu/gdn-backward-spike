# -*- coding: utf-8 -*-
"""Relocate the GGML_OPT_GRAD_RAW dump to the point where the graph is still alive.

Bug found 2026-12-12: the block lives in ggml_opt_eval *after* the `if (!static_graphs)`
teardown that sets `allocated_graph_copy = nullptr`, so its guard always fails and no .f32
files are ever written (grad_audit.py fails with "no gradient files dumped").
Move the block right after ggml_backend_sched_graph_compute(), and only for the training
graph (gb_grad).

Modes: add (relocate) | del (undo, leaves the block where it was originally? no - removes it)
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\ggml\src\ggml-opt.cpp'
START = b'    // GGML_OPT_GRAD_RAW="<dir>|<substr>,<substr>,...": write the gradient and the value of every\n'
END_TAIL = b'        fprintf(stderr, "GRAD_RAW dumped=%lld dir=%s\\n", (long long) n_dumped, rdir.c_str());\n    }\n'
COMPUTE = b'    ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);\n'
GUARD_OLD = b'if (grad_raw != nullptr && grad_raw[0] != 0 && opt_ctx->allocated_graph_copy != nullptr) {'
GUARD_NEW = (b'if (grad_raw != nullptr && grad_raw[0] != 0 && opt_ctx->allocated_graph_copy != nullptr &&\n'
             b'            opt_ctx->allocated_graph == opt_ctx->gb_grad) {')


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(COMPUTE) == 1, b.count(COMPUTE)
        assert b.count(GUARD_OLD) == 1, b.count(GUARD_OLD)
        i = b.find(START)
        assert i > 0
        j = b.find(END_TAIL, i)
        assert j > i
        block = b[i:j + len(END_TAIL)]
        b = b[:i] + b[j + len(END_TAIL):]          # remove from the dead position
        block = block.replace(GUARD_OLD, GUARD_NEW)
        assert b.count(COMPUTE) == 1
        b = b.replace(COMPUTE, COMPUTE + b'\n' + block)   # insert before the probe-dump section
    elif mode == 'del':
        i = b.find(GUARD_NEW)
        assert i > 0
        s = b.rfind(b'    // GGML_OPT_GRAD_RAW="<dir>', 0, i)
        assert s > 0
        j = b.find(END_TAIL, i)
        assert j > i
        b = b[:s] + b[j + len(END_TAIL):]
    else:
        raise SystemExit('add|del')
    open(P, 'wb').write(b)
    assert b.count(b'\r\n') == 0
    print('%s ok bytes=%d' % (mode, len(b)))


main()
