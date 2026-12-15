// Benchmark ggml_out_prod on the shapes left in the Qwen3.5 training graph.
// Also checks the backend result against a straightforward double-precision
// reference computed on the host, so kernel variants (scalar vs 4x4 blocked)
// and strided operands can be validated at the real shapes.
// Usage: outprod_bench [cpu|vk] [iterations]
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

static void upload_f32(ggml_tensor * t, const std::vector<float> & host) {
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(host.size());
        for (size_t i = 0; i < host.size(); ++i) half[i] = ggml_fp32_to_fp16(host[i]);
        ggml_backend_tensor_set(t, half.data(), 0, half.size()*sizeof(half[0]));
    } else {
        ggml_backend_tensor_set(t, host.data(), 0, host.size()*sizeof(host[0]));
    }
}

static float b_val(int64_t j, int64_t kk, int64_t b2) {
    return 0.1f + 0.9f*sinf(0.037f*(float)kk + 0.011f*(float)j + 0.029f*(float)b2);
}

// bmode 0: contiguous b [n,k,bs*nr]
// bmode 1: b = transpose(base [k,n,bs*nr])  -> nb10 = k elements
// bmode 2: b = view of base [n+8,k,bs*nr] with nb11 = (n+8) elements
static int run_case(ggml_backend_t backend, ggml_type type_a, int64_t m, int64_t n,
                    int64_t k, int64_t bs, int64_t nr, int bmode, int iters) {
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, m, k, bs);
    ggml_tensor * b = nullptr;
    ggml_tensor * b_store = nullptr; // the tensor actually uploaded
    if (bmode == 1) {
        ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, bs*nr);
        b = ggml_transpose(ctx, base);
        b_store = base;
    } else if (bmode == 2) {
        ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n + 8, k, bs*nr);
        b = ggml_view_3d(ctx, base, n, k, bs*nr, (n + 8)*sizeof(float), (n + 8)*k*sizeof(float), 0);
        b_store = base;
    } else {
        b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, k, bs*nr);
        b_store = b;
    }
    ggml_tensor * out = ggml_out_prod(ctx, a, b);
    ggml_set_name(out, "outprod_bench");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) return 1;

    // values that live on the device (f16 inputs are rounded); logical layout
    std::vector<float> ha(ggml_nelements(a));
    for (size_t i = 0; i < ha.size(); ++i) {
        ha[i] = 0.1f + 0.9f*sinf(0.031f*(float)i + 0.37f);
        if (type_a == GGML_TYPE_F16) {
            ha[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ha[i]));
        }
    }
    std::vector<float> hb_log(n*k*bs*nr);
    for (int64_t b2 = 0; b2 < bs*nr; ++b2) {
        for (int64_t kk = 0; kk < k; ++kk) {
            for (int64_t j = 0; j < n; ++j) {
                hb_log[j + n*(kk + k*b2)] = b_val(j, kk, b2);
            }
        }
    }
    std::vector<float> hb_store(ggml_nelements(b_store), 0.0f);
    if (bmode == 1) {
        // base [k,n,bs*nr]: element (kk,j,b2)
        for (int64_t b2 = 0; b2 < bs*nr; ++b2)
            for (int64_t j = 0; j < n; ++j)
                for (int64_t kk = 0; kk < k; ++kk)
                    hb_store[kk + k*(j + n*b2)] = hb_log[j + n*(kk + k*b2)];
    } else if (bmode == 2) {
        // base [n+8,k,bs*nr]: element (j,kk,b2)
        for (int64_t b2 = 0; b2 < bs*nr; ++b2)
            for (int64_t kk = 0; kk < k; ++kk)
                for (int64_t j = 0; j < n; ++j)
                    hb_store[j + (n + 8)*(kk + k*b2)] = hb_log[j + n*(kk + k*b2)];
    } else {
        hb_store = hb_log;
    }
    upload_f32(a, ha);
    upload_f32(b_store, hb_store);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;

    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, result.size()*sizeof(result[0]));
    double sum = 0.0;
    bool finite = true;
    for (float v : result) {
        finite = finite && std::isfinite(v);
        sum += v;
    }

    // host reference: dst[m, n, b2] = sum_k a[m, k, b2/nr] * b[n, k, b2]
    const int64_t b2n = bs*nr;
    double max_abs = 0.0;
    double max_rel = 0.0;
    if (ggml_nelements(out) <= (int64_t) 16*1024*1024) {
        for (int64_t b2 = 0; b2 < b2n; ++b2) {
            const int64_t a2 = b2 / nr;
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t i = 0; i < m; ++i) {
                    double acc = 0.0;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        acc += (double) ha[i + m*(kk + k*a2)] * (double) hb_log[j + n*(kk + k*b2)];
                    }
                    const int64_t oi = i + m*(j + n*b2);
                    const double d = std::fabs((double) result[oi] - acc);
                    const double r = d / (std::fabs(acc) > 1.0 ? std::fabs(acc) : 1.0);
                    if (d > max_abs) max_abs = d;
                    if (r > max_rel) max_rel = r;
                }
            }
        }
    }

    const double gflops = 2.0*m*n*k*bs*nr/ms/1e6;
    printf("%s m=%lld n=%lld k=%lld bs=%lld nr=%lld bmode=%d: %8.3f ms %8.2f GFLOP/s checksum=%12.6f finite=%d err_abs=%.3e err_rel=%.3e\n",
           ggml_type_name(type_a), (long long)m, (long long)n, (long long)k, (long long)bs,
           (long long)nr, bmode, ms, gflops, sum, (int)finite, max_abs, max_rel);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return (finite && max_rel < 1e-5) ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool vk = argc > 1 && strcmp(argv[1], "vk") == 0;
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    ggml_backend_t backend = vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!backend) return 1;
    printf("backend: %s, iterations: %d\n", ggml_backend_name(backend), iters);
    int fails = 0;
    fails += run_case(backend, GGML_TYPE_F32, 128,  64,  64, 16, 4, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32,  64, 128,  64, 16, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32, 128, 128, 128, 16, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32, 256, 256, 256,  8, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32,   8, 256, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32,   8, 3584, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32,   8, 1024, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32,   8,  512, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32, 1024,   8, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F16,  16, 256, 1024, 1, 1, 0, iters);
    fails += run_case(backend, GGML_TYPE_F32, 128, 128, 128,  8, 1, 1, iters);
    fails += run_case(backend, GGML_TYPE_F32, 128, 128, 128,  8, 1, 2, iters);
    ggml_backend_free(backend);
    return fails != 0;
}
