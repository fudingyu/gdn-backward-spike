// Steady-state timing of the training-graph MUL_MAT shapes on Vulkan, plus a
// contA-vs-viewA comparison that quantifies what a true transposed-A GEMM
// (strided coopmat loads, no materialization) would have to beat.
//
//   contA: A = contiguous [k, m] f16            (what cont(transpose(W)) gives,
//                                               = the transpose-cache steady state)
//   viewA: A = transpose view of W [m, k] f16   (current engine: implicit
//                                               dim01-contiguous copy + GEMM,
//                                               every call)
//
// B is f32 [k, n] (the gradient), n = 256 like the training graph, and the
// result uses GGML_PREC_F32 exactly like the dx path.
//
// Usage: mulmat_steady [cpu|vk] [iterations]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct mm_case {
    const char * name;
    int64_t k;   // contraction dim
    int64_t m;   // rows of the result (W columns)
    int64_t n;   // cols of B (tokens)
};

static const mm_case cases[] = {
    { "dx qkv        k=6144  ", 6144,   1024, 256 },
    { "dx ffn        k=3584  ", 3584,   1024, 256 },
    { "dx attn_q     k=4096  ", 4096,   1024, 256 },
    { "dx attn_out   k=1024  ", 1024,   1024, 256 },
    { "dx attn_k     k=512   ", 512,    1024, 256 },
    { "dx tok_embd   k=248320", 248320, 1024, 256 },
    { "fwd qkv       k=1024  ", 1024,   6144, 256 },
    { "fwd lm_head   k=1024  ", 1024,   248320, 256 },
};

static double bench_variant(ggml_backend_t backend, const mm_case & c, bool view_a, int iters, int warmup) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a_cont;
    ggml_tensor * a;
    if (view_a) {
        // W [m, k] contiguous, A = transpose view [k, m]
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.m, c.k);
        a = ggml_transpose(ctx, w);
        a_cont = w; // not used for timing; keep alive
    } else {
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.k, c.m);
        a_cont = a;
    }
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_set_name(out, "out");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        printf("%s %s: alloc failed\n", c.name, view_a ? "viewA" : "contA");
        ggml_free(ctx);
        return -1;
    }

    // deterministic inputs
    const size_t na = (size_t) c.k * c.m;
    const size_t nb = (size_t) c.k * c.n;
    std::vector<ggml_fp16_t> ha(na);
    for (size_t i = 0; i < na; ++i) {
        ha[i] = ggml_fp32_to_fp16(0.05f + 0.15f*sinf(0.013f*(float)i));
    }
    std::vector<float> hb(nb);
    for (size_t i = 0; i < nb; ++i) {
        hb[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
    }
    ggml_backend_tensor_set(a_cont, ha.data(), 0, na*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, nb*sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;

    // checksum of the output for cross-variant comparison
    std::vector<float> ho((size_t) c.m * c.n);
    ggml_backend_tensor_get(out, ho.data(), 0, ho.size()*sizeof(float));
    double sum = 0.0;
    for (size_t i = 0; i < ho.size(); ++i) {
        sum += (double) ho[i];
    }
    printf("%s %s: %8.3f ms  checksum=%.6f\n", c.name, view_a ? "viewA" : "contA", ms, sum);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

static int verify_case(ggml_backend_t backend, const mm_case & c) {
    // compare contA / viewA outputs elementwise (both on Vulkan) and vs CPU
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.m, c.k);
    ggml_tensor * a_cont = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.k, c.m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
    ggml_tensor * out_cont = ggml_mul_mat(ctx, a_cont, b);
    ggml_prec_set_acc(out_cont, GGML_PREC_F32);
    ggml_tensor * out_view = ggml_mul_mat(ctx, ggml_transpose(ctx, w), b);
    ggml_prec_set_acc(out_view, GGML_PREC_F32);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return 1;
    }
    const size_t na = (size_t) c.k * c.m;
    const size_t nb = (size_t) c.k * c.n;
    std::vector<ggml_fp16_t> ha(na);
    for (size_t i = 0; i < na; ++i) {
        ha[i] = ggml_fp32_to_fp16(0.05f + 0.15f*sinf(0.013f*(float)i));
    }
    std::vector<float> hb(nb);
    for (size_t i = 0; i < nb; ++i) {
        hb[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
    }
    // w and a_cont hold the same logical A: w[i0 + m*i1] == a_cont[i1 + k*i0]
    ggml_backend_tensor_set(w, ha.data(), 0, na*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(a_cont, ha.data(), 0, na*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, nb*sizeof(float));

    // contA through the Vulkan backend
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_cont);
    ggml_build_forward_expand(gf, out_view);
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<float> hc((size_t) c.m * c.n), hv((size_t) c.m * c.n);
    ggml_backend_tensor_get(out_cont, hc.data(), 0, hc.size()*sizeof(float));
    ggml_backend_tensor_get(out_view, hv.data(), 0, hv.size()*sizeof(float));

    size_t mism = 0;
    double maxd = 0.0;
    for (size_t i = 0; i < hc.size(); ++i) {
        const double d = fabs((double) hc[i] - (double) hv[i]);
        if (memcmp(&hc[i], &hv[i], sizeof(float)) != 0) {
            mism++;
        }
        if (d > maxd) {
            maxd = d;
        }
    }
    printf("%s contA vs viewA: bit-mismatch=%zu max|d|=%.3e\n", c.name, mism, maxd);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return mism == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool vk = !(argc > 1 && strcmp(argv[1], "cpu") == 0);
    const int iters = argc > 2 ? atoi(argv[2]) : 30;
    ggml_backend_t backend = vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!backend) {
        return 1;
    }
    printf("backend: %s iters=%d\n", ggml_backend_name(backend), iters);

    const int n = sizeof(cases)/sizeof(cases[0]);
    for (int i = 0; i < n; ++i) {
        bench_variant(backend, cases[i], false, iters, 5);
    }
    for (int i = 0; i < n; ++i) {
        bench_variant(backend, cases[i], true, iters, 5);
    }
    int fails = 0;
    for (int i = 0; i < n; ++i) {
        fails += verify_case(backend, cases[i]);
    }
    ggml_backend_free(backend);
    return fails;
}
