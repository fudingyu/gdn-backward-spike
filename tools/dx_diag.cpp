// Diagnose why the token_embd dx GEMM (k=248320, m=1024, n=256) costs ~200 ms inside the
// training graph but ~77 ms standalone, and where its time actually goes.
//
// Three experiments in one binary:
//
//  1. isolate   : time MUL_MAT alone vs CONT(transpose(W)) + MUL_MAT in one graph. If the sum
//                 minus the standalone CONT time is still ~200 ms, the cause is in the graph
//                 context (freshly written A, pool buffers), not the kernel.
//  2. shapes    : sweep m and n at fixed k. Time scales linearly with tile count => latency
//                 bound; linearly with (m+n) => traffic bound.
//  3. batched   : run the same GEMM K times in one graph back to back, which mimics being
//                 surrounded by other work in a long command buffer.
//
// Usage: dx_diag [iters]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const int64_t K = 248320;

static double time_graph(ggml_backend_t backend, ggml_cgraph * gf, int iters, int warmup) {
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / iters;
}

// one MUL_MAT, A already materialized (the standalone baseline)
static double bench_mm_only(ggml_backend_t backend, int64_t m, int64_t n, int iters) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("  mm_only m=%lld n=%lld: alloc failed\n", (long long)m, (long long)n); ggml_free(ctx); return -1; }
    std::vector<ggml_fp16_t> ha((size_t) K * m, ggml_fp32_to_fp16(0.01f));
    std::vector<float> hb((size_t) K * n, 0.01f);
    ggml_backend_tensor_set(a, ha.data(), 0, ha.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const double ms = time_graph(backend, gf, iters, 5);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

// the in-graph shape: A is produced by CONT(transpose(W)) inside the very same graph
static void bench_with_cont(ggml_backend_t backend, int64_t m, int64_t n, int iters) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, m, K);   // [1024, 248320] f16
    ggml_tensor * a = ggml_cont(ctx, ggml_transpose(ctx, w));          // [248320, 1024]
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_tensor * cont_only = ggml_cont(ctx, ggml_transpose(ctx, w));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("  with_cont: alloc failed\n"); ggml_free(ctx); return; }
    std::vector<ggml_fp16_t> hw((size_t) m * K, ggml_fp32_to_fp16(0.01f));
    std::vector<float> hb((size_t) K * n, 0.01f);
    ggml_backend_tensor_set(w, hw.data(), 0, hw.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*sizeof(float));

    ggml_cgraph * g_cont = ggml_new_graph(ctx);
    ggml_build_forward_expand(g_cont, cont_only);
    const double t_cont = time_graph(backend, g_cont, iters, 3);

    ggml_cgraph * g_both = ggml_new_graph(ctx);
    ggml_build_forward_expand(g_both, out);
    const double t_both = time_graph(backend, g_both, iters, 3);

    const double t_mm = bench_mm_only(backend, m, n, iters);
    printf("  isolate: cont %.2f ms + both %.2f ms (delta %.2f) vs mm_only %.2f ms -> ratio %.2f\n",
           t_cont, t_both, t_both - t_cont, t_mm, (t_both - t_cont)/t_mm);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// same GEMM repeated r times inside one graph: mimics a long command buffer
static void bench_repeated(ggml_backend_t backend, int64_t m, int64_t n, int reps, int iters) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    ggml_backend_buffer_t buf0 = nullptr;
    ggml_tensor * last = nullptr;
    for (int r = 0; r < reps; ++r) {
        last = ggml_mul_mat(ctx, a, b);
        ggml_prec_set_acc(last, GGML_PREC_F32);
    }
    buf0 = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf0) { printf("  repeated: alloc failed\n"); ggml_free(ctx); return; }
    std::vector<ggml_fp16_t> ha((size_t) K * m, ggml_fp32_to_fp16(0.01f));
    std::vector<float> hb((size_t) K * n, 0.01f);
    ggml_backend_tensor_set(a, ha.data(), 0, ha.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, last);
    const double ms = time_graph(backend, gf, iters, 2);
    printf("  repeated x%d: %.2f ms/graph -> %.2f ms per GEMM\n", reps, ms, ms/reps);
    ggml_backend_buffer_free(buf0);
    ggml_free(ctx);
}

// drift: time the same GEMM in consecutive blocks to expose clock/thermal drift
static void bench_drift(ggml_backend_t backend, int64_t m, int64_t n, int blocks, int per_block) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("  drift: alloc failed\n"); ggml_free(ctx); return; }
    std::vector<ggml_fp16_t> ha((size_t) K * m, ggml_fp32_to_fp16(0.01f));
    std::vector<float> hb((size_t) K * n, 0.01f);
    ggml_backend_tensor_set(a, ha.data(), 0, ha.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    printf("  drift (block = %d iters):", per_block);
    for (int b = 0; b < blocks; ++b) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < per_block; ++i) ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / per_block;
        printf(" %.1f", ms);
    }
    printf("\n");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 10;
    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) { printf("vulkan init failed\n"); return 1; }

    printf("== 1. isolate: is the in-graph cost the kernel or the context? ==\n");
    bench_with_cont(backend, 1024, 256, iters);

    printf("\n== 2. shapes: how does time scale with m and n? (k=%lld) ==\n", (long long) K);
    printf("   %8s %8s %10s %10s %10s %10s\n", "m", "n", "ms", "GFLOPS", "ms/GFLOP", "tiles(64)");
    const int64_t ms_[] = { 256, 512, 1024, 2048 };
    const int64_t ns_[] = { 64, 128, 256 };
    for (int64_t m : ms_) {
        for (int64_t n : ns_) {
            const double t = bench_mm_only(backend, m, n, iters);
            if (t < 0) continue;
            const double gflop = 2.0 * (double) m * (double) n * (double) K / 1e9;
            printf("   %8lld %8lld %10.2f %10.1f %10.3f %10lld\n",
                   (long long) m, (long long) n, t, gflop/(t/1000.0),
                   t/gflop, (long long) ((m/64) * (n/64)));
        }
    }

    printf("\n== 4. drift: is the in-graph slowdown clock/thermal? ==\n");
    bench_drift(backend, 1024, 256, 12, 5);

    printf("\n== 5. roofline: same bytes moved, different tile counts ==\n");
    printf("   %8s %8s %8s %10s %8s %9s %9s %9s\n",
           "k", "m", "n", "ms", "GFLOPS", "traffic_GiB", "GB/s_min", "tiles");
    {
        struct roofline_case { int64_t k, m, n; const char * why; } rc[] = {
            { 248320, 1024,  256, "the training shape (64 tiles)" },
            { 62080,  4096, 1024, "same A/B bytes, 1024 tiles, 4x flops" },
            { 31040,  8192, 1024, "same A bytes, 2048 tiles, 8x flops" },
            {  1024, 248320,  256, "the fwd lm_head shape (short k, huge m)" },
            {  6144,   1024,  256, "dx qkv (short k, small m)" },
        };
        for (auto & c : rc) {
            ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.k, c.m);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
            ggml_tensor * out = ggml_mul_mat(ctx, a, b);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) { printf("   roofline alloc failed (needs %.1f GiB)\n",
                              ((double) c.k*c.m*2 + (double) c.k*c.n*4)/1073741824.0); ggml_free(ctx); continue; }
            std::vector<ggml_fp16_t> ha((size_t) c.k*c.m, ggml_fp32_to_fp16(0.01f));
            std::vector<float> hb((size_t) c.k*c.n, 0.01f);
            ggml_backend_tensor_set(a, ha.data(), 0, ha.size()*sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            const double t = time_graph(backend, gf, 5, 3);
            const double gflop = 2.0*(double) c.k*(double) c.m*(double) c.n/1e9;
            // minimal traffic: A read once, B read once, out written once
            const double min_bytes = (double) c.k*c.m*2 + (double) c.k*c.n*4 + (double) c.m*c.n*4;
            printf("   %8lld %8lld %8lld %10.2f %8.0f %9.2f %9.1f %9lld   %s\n",
                   (long long) c.k, (long long) c.m, (long long) c.n, t, gflop/(t/1000.0),
                   min_bytes/1073741824.0, min_bytes/(t/1000.0)/1e9,
                   (long long) ((c.m/64)*(c.n/64)), c.why);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    printf("\n== 3. repeated in one graph (tests co-tenancy / command buffer length) ==\n");
    for (int reps : { 1, 4, 16 }) {
        bench_repeated(backend, 1024, 256, reps, 4);
    }

    ggml_backend_free(backend);
    return 0;
}
