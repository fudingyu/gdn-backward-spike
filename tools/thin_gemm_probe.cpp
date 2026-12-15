// Thin-GEMM under-utilization probe (ANALYSIS-new-directions.md §3.2).
//
// The training graph has 186x MUL_MAT[8,256] + 186x OUT_PROD[8,256] (f32, s tile,
// grid = 8 workgroups on 12 CUs). This probe times the real shapes standalone and
// sweeps m (8/16/32/64/128) at fixed k=1024, n=256 to quantify the utilization cliff
// and what a "concat along m" (m=80) would buy.
//
// Also times the LoRA forward shape mul_mat(A[k,8], x[n,256]) (f16 x f32).
//
// Usage: thin_gemm_probe [vk|cpu] [iters]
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

struct tg_case {
    const char * name;
    int64_t k;
    int64_t m;
    int64_t n;
    ggml_type ta;   // A type (f16 for weight-side, f32 for grad-side)
    ggml_type tb;   // B type
};

static double bench_one(ggml_backend_t backend, const tg_case & c, int iters, int warmup) {
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, c.ta, c.k, c.m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, c.tb, c.k, c.n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("%s: alloc failed\n", c.name); ggml_free(ctx); return -1; }

    const size_t na = (size_t) c.k * c.m;
    const size_t nb = (size_t) c.k * c.n;
    if (c.ta == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> ha(na);
        for (size_t i = 0; i < na; ++i) ha[i] = ggml_fp32_to_fp16(0.05f + 0.15f*sinf(0.013f*(float)i));
        ggml_backend_tensor_set(a, ha.data(), 0, na*sizeof(ggml_fp16_t));
    } else {
        std::vector<float> ha(na);
        for (size_t i = 0; i < na; ++i) ha[i] = 0.05f + 0.15f*sinf(0.013f*(float)i);
        ggml_backend_tensor_set(a, ha.data(), 0, na*sizeof(float));
    }
    {
        std::vector<float> hb(nb);
        for (size_t i = 0; i < nb; ++i) hb[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
        ggml_backend_tensor_set(b, hb.data(), 0, nb*sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < warmup; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/iters;

    // checksum for sanity
    std::vector<float> ho((size_t) c.m * c.n);
    ggml_backend_tensor_get(out, ho.data(), 0, ho.size()*sizeof(float));
    double sum = 0.0;
    for (double v : ho) sum += v;
    printf("%-34s %8.3f ms  checksum=%.4e\n", c.name, ms, sum);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

int main(int argc, char ** argv) {
    const bool vk = !(argc > 1 && strcmp(argv[1], "cpu") == 0);
    const int iters = argc > 2 ? atoi(argv[2]) : 50;
    ggml_backend_t backend = vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!backend) return 1;
    printf("backend: %s iters=%d\n", ggml_backend_name(backend), iters);

    // 1) The exact training-graph thin shapes (LoRA backward, f32 x f32).
    //    186 nodes each of: dA = OUT_PROD(a_f32[8? ...]) and dX = MUL_MAT[8,256].
    bench_one(backend, { "train dX lora_a  m=8   k=1024", 1024, 8,   256, GGML_TYPE_F32, GGML_TYPE_F32 }, iters, 10);
    bench_one(backend, { "train dX lora_b  m=8   k=3584", 3584, 8,   256, GGML_TYPE_F32, GGML_TYPE_F32 }, iters, 10);
    // 2) m sweep at k=1024, n=256 (f32 x f32): where does utilization turn on?
    for (int64_t m : {8, 16, 32, 64, 128}) {
        char nm[64]; snprintf(nm, sizeof nm, "sweep f32  m=%-4lld k=1024 n=256", (long long) m);
        bench_one(backend, { nm, 1024, m, 256, GGML_TYPE_F32, GGML_TYPE_F32 }, iters, 10);
    }
    // 3) concat-along-m hypothesis: 10 ops of m=8 vs 1 op of m=80 (same total work).
    bench_one(backend, { "10x m=8 (total 80 rows) ", 1024, 8, 256, GGML_TYPE_F32, GGML_TYPE_F32 }, iters, 10);
    bench_one(backend, { "1x  m=80 concat equiv   ", 1024, 80, 256, GGML_TYPE_F32, GGML_TYPE_F32 }, iters, 10);
    // 4) LoRA forward: A f16 [k,8] x x f32? (real fwd is f16 x f16/bf16 activations; approximate f16 x f32)
    bench_one(backend, { "fwd lora f16 m=8 k=1024 ", 1024, 8, 256, GGML_TYPE_F16, GGML_TYPE_F32 }, iters, 10);
    // 5) reference big GEMM for context
    bench_one(backend, { "ref dx qkv m=1024 k=6144", 6144, 1024, 256, GGML_TYPE_F16, GGML_TYPE_F32 }, iters, 5);

    ggml_backend_free(backend);
    return 0;
}
