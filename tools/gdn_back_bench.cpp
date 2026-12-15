// Bench the fused GDN backward kernels at real per-layer shapes on a backend.
// Usage: gdn_back_bench [cpu|vk] [S Hq Hv T B K iters]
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

int main(int argc, char ** argv) {
    const bool use_vk = argc > 1 && strcmp(argv[1], "vk") == 0;
    const int64_t S  = argc > 2 ? atoll(argv[2]) : 128;
    const int64_t Hq = argc > 3 ? atoll(argv[3]) : 16;
    const int64_t Hv = argc > 4 ? atoll(argv[4]) : 16;
    const int64_t T  = argc > 5 ? atoll(argv[5]) : 256;
    const int64_t B  = argc > 6 ? atoll(argv[6]) : 1;
    const int64_t K  = argc > 7 ? atoll(argv[7]) : 1;
    const int64_t iters = argc > 8 ? atoll(argv[8]) : 5;

    struct ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    auto mk = [&](int64_t n0, int64_t n1, int64_t n2, int64_t n3, const char * nm) {
        auto t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_name(t, nm);
        return t;
    };
    auto q     = mk(S, Hq, T, B, "q");
    auto k     = mk(S, Hq, T, B, "k");
    auto v     = mk(S, Hv, T, B, "v");
    auto g     = mk(1, Hv, T, B, "g");
    auto beta  = mk(1, Hv, T, B, "beta");
    auto state = mk(S, S,  Hv, B, "state");
    auto grad  = mk(S*Hv, T*B + K*S*B, 1, 1, "grad");
    auto out   = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
    auto st    = ggml_gated_delta_net_back_states(ctx, q, k, v, g, beta, state, K);
    auto bk    = ggml_gated_delta_net_back(ctx, q, k, v, g, beta, state, grad, st, K);

    ggml_backend_t backend;
    if (use_vk) {
        backend = ggml_backend_vk_init(0);
        if (!backend) { printf("no vulkan backend\n"); return 1; }
    } else {
        backend = ggml_backend_cpu_init();
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("alloc failed\n"); return 1; }

    // deterministic fill
    auto fill = [&](struct ggml_tensor * t, float a, float b, float ph) {
        std::vector<float> h(ggml_nelements(t));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) h[i] = a + b*sinf(0.7f*(float)i + ph);
        ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(float));
    };
    fill(q, 0.0f, 0.4f, 0.1f); fill(k, 0.1f, 0.4f, 1.0f); fill(v, -0.2f, 0.6f, 2.0f);
    fill(g, -0.8f, 0.3f, 3.0f); fill(beta, 0.6f, 0.2f, 4.0f); fill(state, 0.0f, 0.2f, 5.0f);
    { std::vector<float> ones(ggml_nelements(grad), 1.0f); ggml_backend_tensor_set(grad, ones.data(), 0, ones.size()*sizeof(float)); }

    auto gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    auto gs = ggml_new_graph(ctx);
    ggml_build_forward_expand(gs, st);
    auto gb = ggml_new_graph(ctx);
    ggml_build_forward_expand(gb, bk);

    for (int64_t i = 0; i < 2; ++i) {
        ggml_backend_graph_compute(backend, gb);
    }
    ggml_backend_synchronize(backend);

    using clk = std::chrono::steady_clock;
    auto time_it = [&](ggml_cgraph * g) {
        auto t0 = clk::now();
        for (int64_t i = 0; i < iters; ++i) {
            ggml_backend_graph_compute(backend, g);
        }
        ggml_backend_synchronize(backend);
        return 1000.0 * std::chrono::duration<double>(clk::now() - t0).count() / iters;
    };
    const double ms_states = time_it(gs);
    const double ms_all    = time_it(gb);
    const double ms_fwd    = time_it(gf);
    printf("  forward alone: %.3f ms/iter, back_states alone: %.3f ms/iter, scan+grads: %.3f ms/iter\n",
           ms_fwd, ms_states, ms_all - ms_states);

    printf("%s S=%lld Hq=%lld Hv=%lld T=%lld B=%lld K=%lld: back_states + back %.3f ms/iter (%lld iters)\n",
           use_vk ? "vk" : "cpu", (long long)S, (long long)Hq, (long long)Hv, (long long)T, (long long)B, (long long)K,
           ms_all, (long long)iters);

    ggml_backend_free(backend);
    ggml_free(ctx);
    return 0;
}
