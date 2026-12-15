// Probe: is the dx tok_embd GEMM's 2x gap vs the forward orientation caused by
// the f32 accumulator (PREC_F32) coopmat rate? Time the same shape with
// PREC_F32 vs default (f16 acc).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double run(ggml_backend_t backend, int64_t k, int64_t m, int64_t n, bool prec_f32, int iters) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    if (prec_f32) ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return -1; }
    const size_t na = (size_t) k * m, nb = (size_t) k * n;
    std::vector<ggml_fp16_t> ha(na);
    for (size_t i = 0; i < na; ++i) ha[i] = ggml_fp32_to_fp16(0.05f + 0.15f*sinf(0.013f*(float)i));
    std::vector<float> hb(nb);
    for (size_t i = 0; i < nb; ++i) hb[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
    ggml_backend_tensor_set(a, ha.data(), 0, na*2);
    ggml_backend_tensor_set(b, hb.data(), 0, nb*4);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 5; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/iters;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 20;
    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) return 1;
    struct { const char * name; int64_t k, m, n; } cases[] = {
        { "dx tok_embd k=248320 m=1024 n=256", 248320, 1024, 256 },
        { "dx qkv      k=6144   m=1024 n=256", 6144,   1024, 256 },
    };
    for (auto & c : cases) {
        const double f32ms = run(backend, c.k, c.m, c.n, true, iters);
        const double f16ms = run(backend, c.k, c.m, c.n, false, iters);
        const double gflop = 2.0 * c.k * c.m * c.n / 1e9;
        printf("%s: f32acc %.1f ms (%.2f TFLOP/s) | f16acc %.1f ms (%.2f TFLOP/s) | ratio %.2fx\n",
               c.name, f32ms, gflop/f32ms/1000.0, f16ms, gflop/f16ms/1000.0, f32ms/f16ms);
    }
    ggml_backend_free(backend);
    return 0;
}
