# -*- coding: utf-8 -*-
"""Temporary diagnostic for the GGML_OPT_GRAD_RAW dump (LF file, byte-level edits)."""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\ggml\src\ggml-opt.cpp'
ANCHOR = (b'    static const char * grad_raw = getenv("GGML_OPT_GRAD_RAW");\n'
          b'    if (grad_raw != nullptr && grad_raw[0] != 0 && opt_ctx->allocated_graph_copy != nullptr) {\n'
          b'        struct ggml_cgraph * gg = opt_ctx->allocated_graph_copy;\n')

DBG = (b'        {\n'
       b'            int npar = 0, ngr = 0, nf32 = 0, ncont = 0, ndat = 0, nname = 0;\n'
       b'            for (int i2 = 0; i2 < gg->n_nodes; ++i2) {\n'
       b'                struct ggml_tensor * t2 = gg->nodes[i2];\n'
       b'                if (t2->flags & GGML_TENSOR_FLAG_PARAM) { ++npar;\n'
       b'                    if (t2->type == GGML_TYPE_F32) ++nf32;\n'
       b'                    if (ggml_is_contiguous(t2)) ++ncont;\n'
       b'                    if (t2->data != nullptr) ++ndat;\n'
       b'                    if (strstr(t2->name, "lora") != nullptr) ++nname;\n'
       b'                    if (ggml_graph_get_grad(gg, t2) != nullptr) ++ngr;\n'
       b'                }\n'
       b'            }\n'
       b'            fprintf(stderr, "GRAD_RAW_DBG nodes=%d leafs=%d params=%d f32=%d cont=%d data=%d lora_name=%d with_grad=%d\\n",\n'
       b'                    gg->n_nodes, gg->n_leafs, npar, nf32, ncont, ndat, nname, ngr);\n'
       b'        }\n')


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(ANCHOR) == 1, b.count(ANCHOR)
        assert b'GRAD_RAW_DBG' not in b
        b = b.replace(ANCHOR, ANCHOR + DBG)
    elif mode == 'del':
        assert b.count(DBG) == 1, b.count(DBG)
        b = b.replace(DBG, b'')
        assert b'GRAD_RAW_DBG' not in b
    else:
        raise SystemExit('add|del')
    open(P, 'wb').write(b)
    assert b.count(b'\r\n') == 0
    print('%s ok bytes=%d' % (mode, len(b)))


main()
