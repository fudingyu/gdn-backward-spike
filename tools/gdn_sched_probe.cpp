// Minimal repro: run the fused GDN backward through ggml_backend_sched (Vulkan + CPU),
// as the training graph does, and dump the packed gradients.
// Usage: gdn_sched_probe [S Hq Hv T B K]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static ggml_backend_t g_backend = nullptr;

static void t_set(struct ggml_tensor * t, const std::vector<float> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

static std::vector<float> t_get(struct ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

int main(int argc, char ** argv) {
    const int64_t S  = argc > 1 ? atoll(argv[1]) : 128;
    const int64_t Hq = argc > 2 ? atoll(argv[2]) : 16;
    const int64_t Hv = argc > 3 ? atoll(argv[3]) : 16;
    const int64_t T  = argc > 4 ? atoll(argv[4]) : 256;
    const int64_t B  = argc > 5 ? atoll(argv[5]) : 1;
    const int64_t K  = argc > 6 ? atoll(argv[6]) : 1;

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

    ggml_backend_t vk  = ggml_backend_vk_init(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!vk) { printf("no vulkan backend\n"); return 1; }

    ggml_backend_t backends[2] = { vk, cpu };
    ggml_backend_buffer_type_t bufts[2] = {
        ggml_backend_get_default_buffer_type(vk),
        ggml_backend_get_default_buffer_type(cpu),
    };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);

    auto gs = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
    ggml_build_forward_expand(gs, st);
    auto gb = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
    ggml_build_forward_expand(gb, bk);

    ggml_backend_sched_reserve(sched, gs);
    ggml_backend_sched_reserve(sched, gb);

    // allocate through the sched (this is what llama.cpp does)
    ggml_backend_sched_alloc_graph(sched, gb);

    auto fill = [&](struct ggml_tensor * t, float a, float b, float ph) {
        std::vector<float> h(ggml_nelements(t));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) h[i] = a + b*sinf(0.7f*(float)i + ph);
        t_set(t, h);
    };
    fill(q, 0.0f, 0.4f, 0.1f); fill(k, 0.1f, 0.4f, 1.0f); fill(v, -0.2f, 0.6f, 2.0f);
    fill(g, -0.8f, 0.3f, 3.0f); fill(beta, 0.6f, 0.2f, 4.0f); fill(state, 0.0f, 0.2f, 5.0f);
    { std::vector<float> ones(ggml_nelements(grad), 1.0f); t_set(grad, ones); }

    const enum ggml_status st1 = ggml_backend_sched_graph_compute(sched, gb);
    printf("sched compute status=%s\n", ggml_status_to_string(st1));

    const std::vector<float> pg = t_get(bk);
    const std::vector<float> sc = t_get(st);
    auto sumabs = [](const std::vector<float> & x, int64_t a, int64_t b) {
        double s = 0; for (int64_t i = a; i < b && i < (int64_t) x.size(); i++) s += fabsf(x[i]); return s;
    };
    const int64_t S2 = S*S, HB = Hv*B;
    const int64_t alpha_n = T*S*HB;
    const int64_t states_base = 4*alpha_n + S2*HB + T*S2*HB;
    printf("packed n=%lld sumabs=%.6g first=%.6g\n", (long long) pg.size(), sumabs(pg, 0, pg.size()), pg.empty() ? 0.0 : pg[0]);
    printf("scratch alpha sumabs=%.6g (first=%.6g) states sumabs=%.6g\n",
           sumabs(sc, 0, alpha_n), sc.empty() ? 0.0 : sc[0], sumabs(sc, states_base, states_base + S2*HB));

    ggml_backend_sched_free(sched);
    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    return 0;
}
