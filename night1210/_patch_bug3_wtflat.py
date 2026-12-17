# -*- coding: utf-8 -*-
"""Two env-gated additions (2026-12-15 night, after Round 25c review):

  1) Bug 3 fix behind GGML_OPT_REVERT_RESET_T=1 (default off => behaviour unchanged):
     after a REVERT zeroes the AdamW momenta, also restart the bias correction.  We keep the
     global opt_ctx->iter untouched (logs / check cadence unchanged) and subtract a separate
     offset in the beta1h/beta2h computation instead: rv_bc_off = iter - 1 at the revert, so
     the next step uses effective iter 1 (without the fix, iter stays large and the first
     post-revert step is ~3.16x too large).  Also move `rv_ema = rv_best` after the log line
     so the printed ema is the pre-revert value.

  2) Flat per-position token weights LLAMA_TRAIN_TOKEN_WT_FLAT=<raw f32 file of tokens.size()>:
     entry gt is the weight written into the label at position gt (CE of predicting token
     gt+1); 0 => not supervised.  Generalises LLAMA_TRAIN_TOKEN_WT beyond the 100x16 digit
     table (used to mask the '的' padding of the padded real-task corpora).
"""
import sys

L = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
OPT = L + r'\ggml\src\ggml-opt.cpp'
CTX = L + r'\src\llama-context.cpp'
BS = chr(92)
N = BS + 'n'          # the two characters \n as they appear inside C format strings
CRLF = '\r\n'


def rep(data, old, new, crlf=False):
    if crlf:
        old = old.replace('\n', CRLF)
        new = new.replace('\n', CRLF)
    if isinstance(data, bytes):
        o, n = old.encode(), new.encode()
    else:
        o, n = old, new
    c = data.count(o)
    if c != 1:
        raise SystemExit('FAIL count=%d for: %r' % (c, old[:80]))
    return data.replace(o, n)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'add'
    assert mode in ('add', 'del')

    # ---------------- ggml-opt.cpp (LF) ----------------
    b = open(OPT, 'rb').read()
    b = b.decode('utf-8')
    if mode == 'add':
        b = rep(b, 'static int64_t rv_every    = 10;\n',
                   'static int64_t rv_every    = 10;\n'
                   'static int64_t rv_bc_off    = 0;    // bias-correction offset after a revert (GGML_OPT_REVERT_RESET_T)\n'
                   'static bool    rv_reset_t   = false;\n')
        b = rep(b, '        if ((e = getenv("GGML_OPT_REVERT_EVERY"))    != nullptr) rv_every    = atoll(e) > 0 ? atoll(e) : 10;\n',
                   '        if ((e = getenv("GGML_OPT_REVERT_EVERY"))    != nullptr) rv_every    = atoll(e) > 0 ? atoll(e) : 10;\n'
                   '        if ((e = getenv("GGML_OPT_REVERT_RESET_T"))  != nullptr) rv_reset_t  = atoi(e) != 0;\n')
        b = rep(b,
                '        rv_zero_momenta(opt_ctx);\n'
                '        rv_bad = 0;\n'
                '        rv_ema = rv_best;\n'
                '        rv_reverts++;\n'
                '        fprintf(stderr, "REVERT iter=%lld restored %zu params (best=%.5f ema=%.5f tol=%.3g), reverts=%lld' + N + '",\n'
                '                (long long) opt_ctx->iter, rv_params.size(), rv_best, rv_ema, rv_tol, (long long) rv_reverts);\n',
                '        rv_zero_momenta(opt_ctx);\n'
                '        rv_bad = 0;\n'
                '        rv_reverts++;\n'
                '        fprintf(stderr, "REVERT iter=%lld restored %zu params (best=%.5f ema=%.5f tol=%.3g), reverts=%lld' + N + '",\n'
                '                (long long) opt_ctx->iter, rv_params.size(), rv_best, rv_ema, rv_tol, (long long) rv_reverts);\n'
                '        rv_ema = rv_best;\n'
                '        if (rv_reset_t) {\n'
                '            // GGML_OPT_REVERT_RESET_T=1: restart the AdamW bias correction together with the\n'
                '            // zeroed momenta, so the next step behaves like iter 1 instead of ~3.16x too large.\n'
                '            // Default off => opt_ctx->iter semantics (logs / check cadence) unchanged.\n'
                '            rv_bc_off = opt_ctx->iter - 1;\n'
                '        }\n')
        b = rep(b,
                '                const float beta1h = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter));\n'
                '                const float beta2h = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter));\n',
                '                const int64_t bc_iter = opt_ctx->iter - rv_bc_off;\n'
                '                const float beta1h = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, bc_iter));\n'
                '                const float beta2h = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, bc_iter));\n')
    else:
        b = rep(b, 'static int64_t rv_every    = 10;\n'
                   'static int64_t rv_bc_off    = 0;    // bias-correction offset after a revert (GGML_OPT_REVERT_RESET_T)\n'
                   'static bool    rv_reset_t   = false;\n',
                   'static int64_t rv_every    = 10;\n')
    open(OPT, 'wb').write(b.encode('utf-8'))

    # ---------------- llama-context.cpp (CRLF) ----------------
    c = open(CTX, 'rb').read().decode('utf-8')
    if mode == 'add':
        anchor = ('                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {\n')
        add_block = (
            '                // Generic flat per-position weights (LLAMA_TRAIN_TOKEN_WT_FLAT=<path>): raw f32\n'
            '                // vector of tokens.size() entries; entry gt is the weight of the LABEL at\n'
            '                // position gt (the CE of predicting token gt+1); 0 => not supervised.\n'
            '                static float * wt_flat = nullptr;\n'
            '                static size_t  wt_flat_n = 0;\n'
            '                static bool    wt_flat_init = false;\n'
            '                if (!wt_flat_init) {\n'
            '                    wt_flat_init = true;\n'
            '                    const char * wf_path = getenv("LLAMA_TRAIN_TOKEN_WT_FLAT");\n'
            '                    if (wf_path != nullptr && wf_path[0] != 0) {\n'
            '                        FILE * wf = fopen(wf_path, "rb");\n'
            '                        if (wf != nullptr) {\n'
            '                            fseek(wf, 0, SEEK_END);\n'
            '                            const long sz = ftell(wf);\n'
            '                            fseek(wf, 0, SEEK_SET);\n'
            '                            if (sz == (long) (tokens.size() * sizeof(float))) {\n'
            '                                wt_flat = (float *) malloc(sz);\n'
            '                                if (wt_flat != nullptr && fread(wt_flat, sizeof(float), tokens.size(), wf) != tokens.size()) {\n'
            '                                    free(wt_flat); wt_flat = nullptr;\n'
            '                                }\n'
            '                                wt_flat_n = tokens.size();\n'
            '                                LLAMA_LOG_INFO("%s: flat token weights loaded from %s (%zu entries)' + N + '", __func__, wf_path, wt_flat_n);\n'
            '                            } else {\n'
            '                                LLAMA_LOG_WARN("%s: flat token weights %s: size %ld != tokens.size()*4 = %zu, ignored' + N + '", __func__, wf_path, sz, tokens.size() * sizeof(float));\n'
            '                            }\n'
            '                            fclose(wf);\n'
            '                        }\n'
            '                    }\n'
            '                }\n')
        c2 = rep(c, anchor, add_block + anchor, crlf=True)
        # inside the loop: after the wt_tab block, apply the flat weight
        loop_anchor = (
            '                    if (wt_tab != nullptr) {\n'
            '                        const uint32_t gt  = pos_ctx + pos_batch + pos_ubatch;   // token index inside the window\n'
            '                        const uint32_t rec = gt / 16;\n'
            '                        const uint32_t loc = gt % 16;\n'
            '                        if (rec * 16 + 5 < (uint32_t) tokens.size() && tokens[rec*16+3] == 96040) {\n'
            '                            const llama_token d1 = tokens[rec*16+4];\n'
            '                            const llama_token d2 = tokens[rec*16+5];\n'
            '                            if (d1 >= 15 && d1 <= 24 && d2 >= 15 && d2 <= 24) {\n'
            '                                onef = wt_tab[((d1 - 15) * 10 + (d2 - 15)) * 16 + loc];\n'
            '                            }\n'
            '                        }\n'
            '                    }\n')
        flat_use = (
            '                    if (wt_flat != nullptr) {\n'
            '                        const uint32_t gt = pos_ctx + pos_batch + pos_ubatch;\n'
            '                        if (gt < wt_flat_n) {\n'
            '                            onef = wt_flat[gt];\n'
            '                        }\n'
            '                    }\n')
        c2 = rep(c2, loop_anchor, loop_anchor + flat_use, crlf=True)
        c = c2
    open(CTX, 'wb').write(c.encode('utf-8'))
    print(mode, 'ok')


if __name__ == '__main__':
    main()
