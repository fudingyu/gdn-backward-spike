# -*- coding: utf-8 -*-
"""Insert / remove the LLAMA_CTX_PAD switch in src/llama-context.cpp.

The context constructor pads n_ctx (and n_ctx_seq) to a multiple of 256. The training tool needs
n_ubatch == n_ctx for its no-KV-cache graph, so a 32-token record-aligned sample is impossible
with the default padding: -c 32 becomes 256, n_ubatch != n_ctx, and the graph build asserts.
The switch only makes the granularity configurable (default stays 256 => no behaviour change).

Usage: python -I _patch_ctxpad.py add|del
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\src\llama-context.cpp'

OLD_A = b'    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);'
NEW_A_LINES = [
    b'    // LLAMA_CTX_PAD=n: context-size padding granularity (default 256, i.e. unchanged). The',
    b'    // training tool needs n_ubatch == n_ctx for its no-KV-cache graph, so a 32-token',
    b'    // record-aligned sample is impossible with the default padding (-c 32 becomes 256).',
    b'    static const uint32_t ctx_pad = []() {',
    b'        const char * e = getenv("LLAMA_CTX_PAD");',
    b'        return (e != nullptr && atoi(e) > 0) ? (uint32_t) atoi(e) : 256u;',
    b'    }();',
    b'    cparams.n_ctx = GGML_PAD(cparams.n_ctx, ctx_pad);',
]
OLD_B = b'        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);'
NEW_B = b'        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, ctx_pad);'


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    crlf = b.count(bytes([13, 10]))
    bare_lf0 = b.count(bytes([10])) - crlf
    nl = bytes([13, 10]) if crlf > 0 else bytes([10])
    new_a = nl.join(NEW_A_LINES)
    if mode == 'add':
        assert b.count(OLD_A) == 1, 'A count %d' % b.count(OLD_A)
        assert b.count(OLD_B) == 1, 'B count %d' % b.count(OLD_B)
        assert b'LLAMA_CTX_PAD' not in b
        b = b.replace(OLD_A, new_a).replace(OLD_B, NEW_B)
    elif mode == 'del':
        assert b.count(new_a) == 1, 'A block count %d' % b.count(new_a)
        assert b.count(NEW_B) == 1, 'B count %d' % b.count(NEW_B)
        b = b.replace(new_a, OLD_A).replace(NEW_B, OLD_B)
        assert b'LLAMA_CTX_PAD' not in b and b'ctx_pad' not in b
    else:
        raise SystemExit('mode must be add|del')
    # the file is pure CRLF (or pure LF): the number of bare LFs must not change
    bare_lf = b.count(bytes([10])) - b.count(bytes([13, 10]))
    assert bare_lf == bare_lf0, 'line-ending style changed'
    open(P, 'wb').write(b)
    print('%s ok, bytes=%d crlf=%d ctxpad=%d' % (mode, len(b), crlf, b.count(b'LLAMA_CTX_PAD')))


main()
