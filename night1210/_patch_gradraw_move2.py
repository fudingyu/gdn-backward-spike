# -*- coding: utf-8 -*-
"""Relocate GGML_OPT_GRAD_RAW to where the graph copy is alive (v2, brace-correct).

Shape after the patch:

    ggml_backend_sched_graph_compute(...);

    // GGML_OPT_GRAD_RAW=... comment
    static const char * grad_raw = getenv(...);
    if (grad_raw != nullptr && grad_raw[0] != 0) {
        fprintf(stderr, "GRAD_RAW_GATE copy=%d gf=%d gb_grad=%d gb_opt=%d\\n", ...);
        if (opt_ctx->allocated_graph_copy != nullptr) {
            <original body>
        }
    }
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\ggml\src\ggml-opt.cpp'
START = b'    // GGML_OPT_GRAD_RAW="<dir>|<substr>,<substr>,...": write the gradient and the value of every\n'
END_TAIL = b'        fprintf(stderr, "GRAD_RAW dumped=%lld dir=%s\\n", (long long) n_dumped, rdir.c_str());\n    }\n'
BODY_START = b'        struct ggml_cgraph * gg = opt_ctx->allocated_graph_copy;\n'
COMPUTE = b'    ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);\n'


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'del':
        s = b.find(b'    // GGML_OPT_GRAD_RAW="<dir>')
        assert s > 0
        e = b.find(END_TAIL, s)
        assert e > s
        # drop the wrapper's extra closing brace too
        tail = b[e + len(END_TAIL):]
        assert tail.startswith(b'        }\n    }\n'), tail[:40]
        b = b[:s] + tail[len(b'        }\n    }\n'):]
    elif mode == 'add':
        assert b.count(COMPUTE) == 1
        s = b.find(START)
        e = b.find(END_TAIL, s)
        assert s > 0 and e > s
        block = b[s:e + len(END_TAIL)]
        b = b[:s] + b[e + len(END_TAIL):]           # remove the dead copy
        # split the block into comment+static+if header, body, closing brace
        bs = block.find(BODY_START)
        assert bs > 0
        body = block[bs:block.rfind(b'    }\n')]
        header = block[:block.find(b'    if (grad_raw != nullptr')]
        new = (header +
               b'    if (grad_raw != nullptr && grad_raw[0] != 0) {\n'
               b'        fprintf(stderr, "GRAD_RAW_GATE copy=%d gf=%d gb_grad=%d gb_opt=%d\\n",\n'
               b'                opt_ctx->allocated_graph_copy != nullptr,\n'
               b'                opt_ctx->allocated_graph == opt_ctx->gf,\n'
               b'                opt_ctx->allocated_graph == opt_ctx->gb_grad,\n'
               b'                opt_ctx->allocated_graph == opt_ctx->gb_opt);\n'
               b'        if (opt_ctx->allocated_graph_copy != nullptr) {\n' +
               body + b'        }\n    }\n')
        b = b.replace(COMPUTE, COMPUTE + b'\n' + new)
    else:
        raise SystemExit('add|del')
    open(P, 'wb').write(b)
    assert b.count(b'\r\n') == 0
    print('%s ok bytes=%d gate=%d' % (mode, len(b), b.count(b'GRAD_RAW_GATE')))


main()
