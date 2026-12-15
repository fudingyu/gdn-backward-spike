// Compare/time the Vulkan f16 0<->1 transpose path used by
// ggml_cont(ggml_transpose(w)) in training graphs.
// Usage: transpose_cmp [cpu|vk] [iterations]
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

static int run_case(ggml_backend_t backend, ggml_type type, int64_t ne0, int64_t ne1, int iters) {
    // base is contiguous [ne1, ne0]; transpose(base) has ne=[ne0, ne1] with
    // nb0 = ne1*tsize, nb1 = tsize (the layout of the hot training CONT nodes)
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * base = ggml_new_tensor_2d(ctx, type, ne1, ne0);
    ggml_tensor * view = ggml_transpose(ctx, base);
    ggml_tensor * out  = ggml_cont(ctx, view);
    ggml_set_name(out, "transpose_out");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        printf("%s %lld x %lld: alloc failed\n", ggml_type_name(type), (long long)ne0, (long long)ne1);
        ggml_free(ctx);
        return 1;
    }

    // deterministic host-side source values
    const size_t n = (size_t) ne0 * (size_t) ne1;
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) {
        h[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
    }
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> hb(n);
        for (size_t i = 0; i < n; ++i) hb[i] = ggml_fp32_to_fp16(h[i]);
        ggml_backend_tensor_set(base, hb.data(), 0, n*sizeof(hb[0]));
    } else {
        ggml_backend_tensor_set(base, h.data(), 0, n*sizeof(h[0]));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;

    // verify: out[i0 + ne0*i1] == base[i1 + ne1*i0], bit-exact
    size_t mismatches = 0;
    const double gbps = 2.0*n*ggml_type_size(type)/ms/1e6;
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> got(n), exp(n);
        ggml_backend_tensor_get(out, got.data(), 0, n*sizeof(got[0]));
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                exp[i0 + ne0*i1] = ggml_fp32_to_fp16(h[i1 + ne1*i0]);
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != exp[i]) mismatches++;
        }
    } else {
        std::vector<float> got(n), exp(n);
        ggml_backend_tensor_get(out, got.data(), 0, n*sizeof(got[0]));
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                exp[i0 + ne0*i1] = h[i1 + ne1*i0];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(&got[i], &exp[i], sizeof(float)) != 0) mismatches++;
        }
    }

    printf("%s %7lld x %-7lld: %8.3f ms %7.2f GB/s mismatches=%zu\n",
           ggml_type_name(type), (long long)ne0, (long long)ne1, ms, gbps, mismatches);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return mismatches == 0 ? 0 : 1;
}

// pure contiguous f16 copy of the same footprint, as a bandwidth reference
static int run_copy_case(ggml_backend_t backend, int64_t n, int iters) {
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
    ggml_tensor * out = ggml_cont(ctx, src);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return 1; }
    std::vector<ggml_fp16_t> h(n);
    for (int64_t i = 0; i < n; ++i) h[i] = ggml_fp32_to_fp16(0.1f + 0.9f*sinf(0.017f*(float)i));
    ggml_backend_tensor_set(src, h.data(), 0, n*sizeof(h[0]));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;
    printf("f16  copy %lld elems: %8.3f ms %7.2f GB/s\n", (long long)n, ms, 2.0*n*2/ms/1e6);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}

// 4D variant: permute(1,0,2,3) keeps dims 2/3 as batch, same transpose view
static int run_case4d(ggml_backend_t backend, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, int iters) {
    ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * base = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne1, ne0, ne2, ne3);
    ggml_tensor * view = ggml_permute(ctx, base, 1, 0, 2, 3);
    ggml_tensor * out  = ggml_cont(ctx, view);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return 1; }

    const size_t n = (size_t) ne0 * ne1 * ne2 * ne3;
    std::vector<ggml_fp16_t> hb(n), exp(n), got(n);
    for (size_t i = 0; i < n; ++i) hb[i] = ggml_fp32_to_fp16(0.1f + 0.9f*sinf(0.017f*(float)i));
    ggml_backend_tensor_set(base, hb.data(), 0, n*sizeof(hb[0]));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;

    ggml_backend_tensor_get(out, got.data(), 0, n*sizeof(got[0]));
    for (int64_t i3 = 0; i3 < ne3; ++i3)
        for (int64_t i2 = 0; i2 < ne2; ++i2)
            for (int64_t i1 = 0; i1 < ne1; ++i1)
                for (int64_t i0 = 0; i0 < ne0; ++i0)
                    exp[i0 + ne0*(i1 + ne1*(i2 + ne2*i3))] = hb[i1 + ne1*(i0 + ne0*(i2 + ne2*i3))];
    size_t mismatches = 0;
    for (size_t i = 0; i < n; ++i) if (got[i] != exp[i]) mismatches++;
    printf("f16  4d %lldx%lldx%lldx%lld: %8.3f ms %7.2f GB/s mismatches=%zu\n",
           (long long)ne0, (long long)ne1, (long long)ne2, (long long)ne3, ms,
           2.0*n*2/ms/1e6, mismatches);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return mismatches == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool vk = argc > 1 && strcmp(argv[1], "vk") == 0;
    const int iters = argc > 2 ? atoi(argv[2]) : 10;
    ggml_backend_t backend = vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!backend) return 1;
    printf("backend: %s, iterations: %d\n", ggml_backend_name(backend), iters);
    int fails = 0;
    fails += run_copy_case(backend, 248320LL*1024, iters);
    // hot training shapes
    fails += run_case(backend, GGML_TYPE_F16, 248320, 1024, iters);
    fails += run_case(backend, GGML_TYPE_F16,   6144, 1024, iters);
    fails += run_case(backend, GGML_TYPE_F16,   8192, 2048, iters);
    // below the tiled-kernel thresholds -> fallback paths
    fails += run_case(backend, GGML_TYPE_F16,   1024,  512, iters);
    fails += run_case(backend, GGML_TYPE_F16,   1000,   37, iters);
    fails += run_case(backend, GGML_TYPE_F32,   4096, 1024, iters);
    fails += run_case4d(backend, 8192, 1024, 2, 1, iters);
    ggml_backend_free(backend);
    return fails != 0;
}
