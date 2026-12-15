# -*- coding: utf-8 -*-
"""Three bug fixes found 2026-12-14 by the reviewing agent (verified by main agent):

  Bug 1 (CE backward does not multiply by the label-row weight):
      grad = (softmax * row_w - label) * d_by_nrows, with row_w = sum(label row).
      Old code used (softmax - label), so a masked (w=0) row got a +softmax gradient.
      Fix in BOTH kernels: the Vulkan shader and the CPU op.  With a one-hot row
      row_w == 1.0 and the arithmetic is unchanged (bit-identical).

  Bug 3 (REVERT zeroes AdamW m/v but does not restart the bias correction, and prints ema
      after overwriting it with best):
      after zeroing m/v the first step is ~0.1/sqrt(0.001) = 3.16x too large.
      Fix: opt_ctx->iter = 1 (same as MV_RESET already does), print the real ema.

  Bug 5 (LLAMA_TRAIN_LORA_SEED=0 makes xorshift32 output all zeros -> LoRA a=b=0 forever):
      guard: rng == 0 -> fall back to the default constant.

Files: cross_entropy_loss_back.comp (CRLF), ops.cpp (LF), ggml-opt.cpp (LF),
llama-adapter.cpp (CRLF).  Byte-level edits.
"""
import sys

ROOT = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
SHADER = ROOT + r'\ggml\src\ggml-vulkan\vulkan-shaders\cross_entropy_loss_back.comp'
CPU = ROOT + r'\ggml\src\ggml-cpu\ops.cpp'
OPT = ROOT + r'\ggml\src\ggml-opt.cpp'
AD = ROOT + r'\src\llama-adapter.cpp'


def sub(path, old, new, mode):
    b = open(path, 'rb').read()
    if mode == 'add':
        assert b.count(old) == 1, '%s: count(old)=%d' % (path, b.count(old))
        b = b.replace(old, new)
    else:
        assert b.count(new) == 1, '%s: count(new)=%d' % (path, b.count(new))
        b = b.replace(new, old)
    open(path, 'wb').write(b)


# ---------------- Bug 1a: Vulkan shader (CRLF) ----------------
CRLF = bytes([13, 10])
SH_OLD = (b'    const FLOAT_TYPE ls_eps = FLOAT_TYPE(p.param1);' + CRLF +
          b'    const FLOAT_TYPE ls_uni = ls_eps / FLOAT_TYPE(p.KX);' + CRLF +
          b'    const FLOAT_TYPE ls_one = FLOAT_TYPE(1.0f) - ls_eps;' + CRLF +
          CRLF +
          b'    for (uint i = tid; i < p.KX; i += BLOCK_SIZE) {' + CRLF +
          b'        const FLOAT_TYPE sm = exp(FLOAT_TYPE(data_x[off + i]) - max_logit) * inv_sum;' + CRLF +
          b'        const FLOAT_TYPE lbl = ls_uni + ls_one * FLOAT_TYPE(data_y[off + i]);' + CRLF +
          b'        data_d[off + i] = D_TYPE((sm - lbl) * d_by_nrows);' + CRLF +
          b'    }' + CRLF)
SH_NEW = (b'    const FLOAT_TYPE ls_eps = FLOAT_TYPE(p.param1);' + CRLF +
          b'    const FLOAT_TYPE ls_uni = ls_eps / FLOAT_TYPE(p.KX);' + CRLF +
          b'    const FLOAT_TYPE ls_one = FLOAT_TYPE(1.0f) - ls_eps;' + CRLF +
          CRLF +
          b'    // row_w = sum of the label row (1.0 for a plain one-hot target, 0 for a masked row):' + CRLF +
          b'    // grad = softmax * row_w - label. Without it a w=0 row gets a +softmax gradient.' + CRLF +
          b'    FLOAT_TYPE row_w = FLOAT_TYPE(0.0f);' + CRLF +
          b'    for (uint i = tid; i < p.KX; i += BLOCK_SIZE) {' + CRLF +
          b'        row_w += ls_uni + ls_one * FLOAT_TYPE(data_y[off + i]);' + CRLF +
          b'    }' + CRLF +
          b'    row_w = wg_reduce_sum(row_w);' + CRLF +
          CRLF +
          b'    for (uint i = tid; i < p.KX; i += BLOCK_SIZE) {' + CRLF +
          b'        const FLOAT_TYPE sm = exp(FLOAT_TYPE(data_x[off + i]) - max_logit) * inv_sum;' + CRLF +
          b'        const FLOAT_TYPE lbl = ls_uni + ls_one * FLOAT_TYPE(data_y[off + i]);' + CRLF +
          b'        data_d[off + i] = D_TYPE((sm * row_w - lbl) * d_by_nrows);' + CRLF +
          b'    }' + CRLF)

# ---------------- Bug 1b: CPU op (LF) ----------------
CPU_OLD = (b'        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr\n'
           b'        ggml_vec_sub_f32(nc, ds0, ds0, s1);\n'
           b'        ggml_vec_scale_f32(nc, ds0, d_by_nr);\n')
CPU_NEW = (b'        // grad(src0f) = (softmax(src0f) * row_w - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr\n'
           b'        // row_w = sum(src1f) over the row (1 for a plain one-hot row, 0 for a masked row)\n'
           b'        float row_w = 0.0f;\n'
           b'        for (int64_t i = 0; i < nc; ++i) {\n'
           b'            row_w += s1[i];\n'
           b'        }\n'
           b'        ggml_vec_scale_f32(nc, ds0, row_w);\n'
           b'        ggml_vec_sub_f32(nc, ds0, ds0, s1);\n'
           b'        ggml_vec_scale_f32(nc, ds0, d_by_nr);\n')

# ---------------- Bug 3: GGML-OPT revert (LF) ----------------
OPT_OLD = (b'        rv_zero_momenta(opt_ctx);\n'
           b'        rv_bad = 0;\n'
           b'        rv_ema = rv_best;\n'
           b'        rv_reverts++;\n'
           b'        fprintf(stderr, "REVERT iter=%lld restored %zu params (best=%.5f ema=%.5f tol=%.3g), reverts=%lld\\n",\n'
           b'                (long long) opt_ctx->iter, rv_params.size(), rv_best, rv_ema, rv_tol, (long long) rv_reverts);\n')
OPT_NEW = (b'        const double ema_before = rv_ema;\n'
           b'        const long long iter_before = (long long) opt_ctx->iter;\n'
           b'        rv_zero_momenta(opt_ctx);\n'
           b'        // Restart the AdamW bias correction together with the zeroed m/v (MV_RESET does the\n'
           b'        // same): with iter left large the first step after a revert is ~0.1/sqrt(0.001) = 3.16x\n'
           b'        // too large.\n'
           b'        opt_ctx->iter = 1;\n'
           b'        rv_bad = 0;\n'
           b'        rv_ema = rv_best;\n'
           b'        rv_reverts++;\n'
           b'        fprintf(stderr, "REVERT iter=%lld restored %zu params (best=%.5f ema=%.5f tol=%.3g), reverts=%lld\\n",\n'
           b'                iter_before, rv_params.size(), rv_best, ema_before, rv_tol, (long long) rv_reverts);\n')

# ---------------- Bug 5: seed 0 guard (CRLF) ----------------
AD_OLD = (b'        const char * e_lora_seed = getenv("LLAMA_TRAIN_LORA_SEED");' + CRLF +
          b'        if (e_lora_seed != nullptr && e_lora_seed[0] != 0) {' + CRLF +
          b'            rng = (uint32_t) strtoul(e_lora_seed, nullptr, 0);' + CRLF +
          b'            LLAMA_LOG_INFO("%s: LoRA init seed overridden to 0x%08x\\n", __func__, rng);' + CRLF +
          b'        }' + CRLF)
AD_NEW = (b'        const char * e_lora_seed = getenv("LLAMA_TRAIN_LORA_SEED");' + CRLF +
          b'        if (e_lora_seed != nullptr && e_lora_seed[0] != 0) {' + CRLF +
          b'            rng = (uint32_t) strtoul(e_lora_seed, nullptr, 0);' + CRLF +
          b'            if (rng == 0) {' + CRLF +
          b'                rng = 0x9E3779B9u;   // xorshift32 at 0 stays 0 forever -> a=b=0; use the default' + CRLF +
          b'            }' + CRLF +
          b'            LLAMA_LOG_INFO("%s: LoRA init seed overridden to 0x%08x\\n", __func__, rng);' + CRLF +
          b'        }' + CRLF)


def main():
    mode = sys.argv[1]
    assert mode in ('add', 'del')
    sub(SHADER, SH_OLD, SH_NEW, mode)
    sub(CPU, CPU_OLD, CPU_NEW, mode)
    sub(OPT, OPT_OLD, OPT_NEW, mode)
    sub(AD, AD_OLD, AD_NEW, mode)
    print(mode, 'ok')


main()
