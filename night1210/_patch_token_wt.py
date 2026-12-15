# -*- coding: utf-8 -*-
"""Static MemFT-OT: per-(record, position) weights on the training CE, with no new op.

In opt_epoch_iter the labels tensor is a dense one-hot: each supervised position writes 1.0 at
the target token, and ggml_cross_entropy_loss computes -sum(p * log q). Writing w instead of 1.0
therefore scales that position's loss AND its gradient by w — exactly a per-token weight, with
w = 0 meaning "not supervised" (the existing label<0 path is equivalent to w=0).

The weight table is keyed by the record identity, because with the 16-token aligned corpora the
record is identified by its index digits (tokens at local positions 4 and 5, ids 15..24 are
'0'..'9', and token 96040 is '题'). Table: 100 records x 16 positions, little-endian f32.

Env: LLAMA_TRAIN_TOKEN_WT=<path>. Unset => weights are all 1 => bit-identical to the old path
(verified by a 1-epoch regression run and by an all-ones file run).

File is CRLF; edits are byte-level.
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\src\llama-context.cpp'
CRLF = bytes([13, 10])

OLD = (b'                ggml_set_zero(labels);' + CRLF +
       b'                const float onef = 1.0f;' + CRLF +
       b'                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {' + CRLF +
       b'                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;' + CRLF +
       b'                    if (labels_sparse[ilabel] < 0) {' + CRLF +
       b'                        continue;   // GGML_OPT_MASK_PROMPT: not a supervised position' + CRLF +
       b'                    }' + CRLF +
       b'                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);' + CRLF +
       b'                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));' + CRLF +
       b'                }' + CRLF)

NEW = (b'                ggml_set_zero(labels);' + CRLF +
       b'                // Static MemFT-OT: optional per-(record, position) weights (LLAMA_TRAIN_TOKEN_WT).' + CRLF +
       b'                // Writing w instead of 1.0 into the one-hot scales that position\'s CE and gradient' + CRLF +
       b'                // by w, with w=0 equal to "not supervised". Unset => all ones => old behaviour.' + CRLF +
       b'                static float * wt_tab = nullptr;' + CRLF +
       b'                static bool wt_init = false;' + CRLF +
       b'                if (!wt_init) {' + CRLF +
       b'                    wt_init = true;' + CRLF +
       b'                    const char * wt_path = getenv("LLAMA_TRAIN_TOKEN_WT");' + CRLF +
       b'                    if (wt_path != nullptr && wt_path[0] != 0) {' + CRLF +
       b'                        FILE * wt_f = fopen(wt_path, "rb");' + CRLF +
       b'                        if (wt_f != nullptr) {' + CRLF +
       b'                            wt_tab = (float *) malloc(sizeof(float) * 100 * 16);' + CRLF +
       b'                            if (wt_tab != nullptr && fread(wt_tab, sizeof(float), 100 * 16, wt_f) != 100 * 16) {' + CRLF +
       b'                                free(wt_tab); wt_tab = nullptr;' + CRLF +
       b'                            }' + CRLF +
       b'                            fclose(wt_f);' + CRLF +
       b'                            LLAMA_LOG_INFO("%s: token weights loaded from %s (100x16)\\n", __func__, wt_path);' + CRLF +
       b'                        }' + CRLF +
       b'                    }' + CRLF +
       b'                }' + CRLF +
       b'                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {' + CRLF +
       b'                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;' + CRLF +
       b'                    if (labels_sparse[ilabel] < 0) {' + CRLF +
       b'                        continue;   // GGML_OPT_MASK_PROMPT: not a supervised position' + CRLF +
       b'                    }' + CRLF +
       b'                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);' + CRLF +
       b'                    float onef = 1.0f;' + CRLF +
       b'                    if (wt_tab != nullptr) {' + CRLF +
       b'                        const uint32_t gt  = pos_ctx + pos_batch + pos_ubatch;   // token index inside the window' + CRLF +
       b'                        const uint32_t rec = gt / 16;' + CRLF +
       b'                        const uint32_t loc = gt % 16;' + CRLF +
       b'                        if (rec * 16 + 5 < (uint32_t) tokens.size() && tokens[rec*16+3] == 96040) {' + CRLF +
       b'                            const llama_token d1 = tokens[rec*16+4];' + CRLF +
       b'                            const llama_token d2 = tokens[rec*16+5];' + CRLF +
       b'                            if (d1 >= 15 && d1 <= 24 && d2 >= 15 && d2 <= 24) {' + CRLF +
       b'                                onef = wt_tab[((d1 - 15) * 10 + (d2 - 15)) * 16 + loc];' + CRLF +
       b'                            }' + CRLF +
       b'                        }' + CRLF +
       b'                    }' + CRLF +
       b'                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));' + CRLF +
       b'                }' + CRLF)


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(OLD) == 1, b.count(OLD)
        assert b'LLAMA_TRAIN_TOKEN_WT' not in b
        b = b.replace(OLD, NEW)
    elif mode == 'del':
        assert b.count(NEW) == 1, b.count(NEW)
        b = b.replace(NEW, OLD)
        assert b'LLAMA_TRAIN_TOKEN_WT' not in b
    else:
        raise SystemExit('add|del')
    open(P, 'wb').write(b)
    print('%s ok bytes=%d crlf=%d' % (mode, len(b), b.count(CRLF)))


main()
