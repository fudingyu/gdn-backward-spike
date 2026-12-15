# -*- coding: utf-8 -*-
"""Insert / remove the per-token cross-entropy dump (GGML_OPT_TOKCE) in ggml/src/ggml-opt.cpp.

Byte-level edit. The file is LF-only, so the block is LF too (no CRLF handling needed, but the
byte counts are asserted so a mismatch fails loudly instead of silently rewriting the file).

Why: the progress-bar loss is one number for a 256-token packed stream. To split it by token
role (answer digit / index digit / terminator / template) the per-token CE is needed, and it
has to come from the training graph itself - the serving path is a different function on
single-record prompts (12.06 vs 5.20 nats/record, probe_ctx.py).

Usage: python -I _patch_tokce.py add|del
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\ggml\src\ggml-opt.cpp'
NL = bytes([10])

ANCHOR = b'    result->loss.push_back(loss);' + NL

BLOCK_LINES = [
    b'',
    b'    // GGML_OPT_TOKCE=<path> [GGML_OPT_TOKCE_EVERY=n]: append one line per token',
    b'    // (pos, input token, label, cross-entropy, argmax) for this step, so a stream loss can be',
    b'    // split by token role (answer digit / index digit / terminator / template) instead of',
    b'    // being inferred from the total. ~2 MB of readback per token => evaluation runs only.',
    b'    // Default off, no effect otherwise.',
    b'    static const char * tokce_path = getenv("GGML_OPT_TOKCE");',
    b'    static const int64_t tokce_every = []() {',
    b'        const char * e = getenv("GGML_OPT_TOKCE_EVERY");',
    b'        return (e != nullptr && atoll(e) > 0) ? atoll(e) : 1;',
    b'    }();',
    b'    static int64_t tokce_count = 0;',
    b'    if (tokce_path != nullptr && tokce_path[0] != 0 && (opt_ctx->iter % tokce_every) == 0 &&',
    b'            opt_ctx->outputs != nullptr && opt_ctx->outputs->type == GGML_TYPE_F32 &&',
    b'            opt_ctx->inputs  != nullptr && opt_ctx->inputs->type  == GGML_TYPE_I32 &&',
    b'            opt_ctx->labels  != nullptr && opt_ctx->labels->type  == GGML_TYPE_F32) {',
    b'        const int64_t nrow = opt_ctx->outputs->ne[0];',
    b'        // outputs/labels are [n_vocab, n_tokens]; inputs is [n_tokens, ndata_batch] (tokens along ne[0])',
    b'        const int64_t ntok = std::min<int64_t>(opt_ctx->outputs->ne[1], opt_ctx->labels->ne[1]);',
    b'        const int64_t ntin = std::min<int64_t>(ntok, opt_ctx->inputs->ne[0]);',
    b'        std::vector<int32_t> toks(ntin);',
    b'        ggml_backend_tensor_get(opt_ctx->inputs, toks.data(), 0, ntin*sizeof(int32_t));',
    b'        std::vector<float> row(nrow), one(nrow);',
    b'        FILE * f = ggml_fopen(tokce_path, "ab");',
    b'        tokce_count++;',
    b'        // the progress bar prints 5 decimals; finite-difference work needs the raw scalar',
    b'        fprintf(stderr, "TOKCE_LOSS iter=%lld loss=%.9g' + bytes([92]) + b'n", (long long) opt_ctx->iter, (double) loss);',
    b'        if (f != nullptr) {',
    b'            for (int64_t j = 0; j < ntok; ++j) {',
    b'                ggml_backend_tensor_get(opt_ctx->outputs, row.data(), j*nrow*(int64_t)sizeof(float), nrow*(int64_t)sizeof(float));',
    b'                ggml_backend_tensor_get(opt_ctx->labels, one.data(), j*nrow*(int64_t)sizeof(float), nrow*(int64_t)sizeof(float));',
    b'                int64_t lab = -1, am = 0;',
    b'                float mx = -INFINITY;',
    b'                for (int64_t i = 0; i < nrow; ++i) {',
    b'                    if (one[i] > 0.5f && lab < 0) {',
    b'                        lab = i;',
    b'                    }',
    b'                    if (row[i] > row[am]) {',
    b'                        am = i;',
    b'                    }',
    b'                    mx = std::max(mx, row[i]);',
    b'                }',
    b'                double lse = 0.0;',
    b'                for (int64_t i = 0; i < nrow; ++i) {',
    b'                    lse += exp((double) row[i] - (double) mx);',
    b'                }',
    b'                const double ce = lab >= 0 ? (double) mx + log(lse) - (double) row[lab] : -1.0;',
    b'                fprintf(f, "TOKCE iter=%lld step=%lld pos=%lld tok=%d label=%lld ce=%.6f argmax=%lld' + bytes([92]) + b'n",',
    b'                        (long long) opt_ctx->iter, (long long) tokce_count, (long long) j, (int) toks[j],',
    b'                        (long long) lab, ce, (long long) am);',
    b'            }',
    b'            fclose(f);',
    b'        }',
    b'    }',
]
BLOCK = NL.join(BLOCK_LINES) + NL


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(ANCHOR) == 1, 'anchor count %d' % b.count(ANCHOR)
        assert b'GGML_OPT_TOKCE' not in b, 'already patched'
        b = b.replace(ANCHOR, ANCHOR + BLOCK)
    elif mode == 'del':
        assert b.count(BLOCK) == 1, 'block count %d' % b.count(BLOCK)
        b = b.replace(BLOCK, b'')
        assert b'GGML_OPT_TOKCE' not in b
    else:
        raise SystemExit('mode must be add|del')
    assert b.count(bytes([13, 10])) == 0, 'CRLF introduced'
    open(P, 'wb').write(b)
    print('%s ok, bytes=%d tokce=%d' % (mode, len(b), b.count(b'GGML_OPT_TOKCE')))


main()
