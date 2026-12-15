// Direct probe for ggml_gated_delta_net_back: analytic reverse scan vs finite differences.
// Covers GQA (v_repeat > 1) and K=2 state snapshots.
// Usage: gdn_back_probe [cpu|vk]  (default cpu)
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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

static double loss_of(struct ggml_context * ctx, struct ggml_cgraph * gf, struct ggml_tensor * out,
        struct ggml_tensor * grad) {
    GGML_UNUSED(ctx);
    ggml_backend_graph_compute(g_backend, gf);
    const std::vector<float> o = t_get(out);
    const std::vector<float> w = t_get(grad);
    GGML_ASSERT(o.size() == w.size());
    double s = 0.0;
    for (size_t i = 0; i < o.size(); ++i) s += (double) o[i] * w[i];
    return s;
}

int main(int argc, char ** argv) {
    const bool use_vk = argc > 1 && strcmp(argv[1], "vk") == 0;

    struct ggml_init_params ip = { 64u*1024u*1024u, nullptr, true };  // no_alloc: the backend owns the buffers
    struct ggml_context * ctx = ggml_init(ip);

    const int64_t S  = argc > 2 ? atoll(argv[2]) : 16;
    const int64_t Hq = argc > 3 ? atoll(argv[3]) : 1;
    const int64_t H  = argc > 4 ? atoll(argv[4]) : 2;
    const int64_t T  = argc > 5 ? atoll(argv[5]) : 8;
    const int64_t B  = argc > 6 ? atoll(argv[6]) : 1;
    const int64_t K  = argc > 7 ? atoll(argv[7]) : 2;
    printf("config: S=%" PRId64 " Hq=%" PRId64 " H=%" PRId64 " T=%" PRId64 " B=%" PRId64 " K=%" PRId64 "\n",
           S, Hq, H, T, B, K);

    auto mk = [&](int64_t n0, int64_t n1, int64_t n2, int64_t n3, const char * nm) {
        auto t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_name(t, nm);
        return t;
    };
    auto q     = mk(S, Hq, T, B, "q");
    auto k     = mk(S, Hq, T, B, "k");
    auto v     = mk(S, H,  T, B, "v");
    auto g     = mk(1, H,  T, B, "g");
    auto beta  = mk(1, H,  T, B, "beta");
    auto state = mk(S, S,  H, B, "state");

    auto fill = [&](struct ggml_tensor * t, float a, float b, float phase) {
        std::vector<float> host(ggml_nelements(t));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            host[i] = a + b * sinf(0.7f * (float) i + phase);
        }
        t_set(t, host);
    };

    auto out = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
    auto gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    auto grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out->ne[0], out->ne[1]);
    auto states = ggml_gated_delta_net_back_states(ctx, q, k, v, g, beta, state, K);
    auto packed = ggml_gated_delta_net_back(ctx, q, k, v, g, beta, state, grad, states, K);
    auto gb = ggml_new_graph(ctx);
    ggml_build_forward_expand(gb, packed);

    if (use_vk) {
        g_backend = ggml_backend_vk_init(0);
        if (!g_backend) { printf("no vulkan backend\n"); return 1; }
        printf("backend: %s\n", ggml_backend_name(g_backend));
    } else {
        g_backend = ggml_backend_cpu_init();
        printf("backend: %s\n", ggml_backend_name(g_backend));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
    if (!buf) { printf("alloc failed\n"); return 1; }

    // refill after allocation (alloc may zero or the set above already landed; be safe)
    fill(q,     0.0f, 0.4f, 0.1f);
    fill(k,     0.1f, 0.4f, 1.0f);
    fill(v,    -0.2f, 0.6f, 2.0f);
    fill(g,    -0.8f, 0.3f, 3.0f);
    fill(beta,  0.6f, 0.2f, 4.0f);
    fill(state, 0.0f, 0.2f, 5.0f);
    {
        // non-uniform output gradient: a uniform one hides row/column index errors in the
        // reverse scan (dO must be indexed by the row j, not by i)
        std::vector<float> w(ggml_nelements(grad));
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.3f + 0.7f*sinf(0.9f*(float) i + 0.4f);
        t_set(grad, w);
    }

    ggml_backend_graph_compute(g_backend, gf);
    printf("forward out:");
    for (float x : t_get(out)) printf(" %.6f", x);
    printf("\n");

    {
        printf("gb nodes (%d):", ggml_graph_n_nodes(gb));
        for (int i = 0; i < ggml_graph_n_nodes(gb); i++) printf(" %s", ggml_op_name(ggml_graph_node(gb, i)->op));
        printf("\n");
    }
    printf("tensor data ptrs: q=%p k=%p v=%p g=%p beta=%p state=%p grad=%p states=%p packed=%p\n",
           q->data, k->data, v->data, g->data, beta->data, state->data, grad->data, states->data, packed->data);
    {
        std::vector<float> ones(ggml_nelements(packed), -1.0f);
        t_set(packed, ones);
    }
    const enum ggml_status gb_status = ggml_backend_graph_compute(g_backend, gb);
    printf("gb compute status=%d (%s)\n", (int) gb_status, ggml_status_to_string(gb_status));

    const int64_t nq = ggml_nelements(q), nk = ggml_nelements(k), nv = ggml_nelements(v);
    const int64_t ng = ggml_nelements(g), nb = ggml_nelements(beta), ns = ggml_nelements(state);
    std::vector<float> pg = t_get(packed);
    const int64_t off_q = 0, off_k = nq, off_v = nq+nk, off_g = nq+nk+nv, off_b = off_g+ng, off_s = off_b+nb;
    printf("analytic q:");   for (int64_t i = 0; i < nq; ++i) printf(" %.6f", pg[off_q+i]);
    printf("\nanalytic k:");  for (int64_t i = 0; i < nk; ++i) printf(" %.6f", pg[off_k+i]);
    printf("\nanalytic v:");  for (int64_t i = 0; i < nv; ++i) printf(" %.6f", pg[off_v+i]);
    printf("\nanalytic g:");  for (int64_t i = 0; i < ng; ++i) printf(" %.6f", pg[off_g+i]);
    printf("\nanalytic b:");  for (int64_t i = 0; i < nb; ++i) printf(" %.6f", pg[off_b+i]);
    printf("\nanalytic s:");  for (int64_t i = 0; i < ns; ++i) printf(" %.6f", pg[off_s+i]);
    printf("\n");

    {
        std::vector<float> sc = t_get(states);
        printf("scratch full:");
        for (float x : sc) printf(" %.5f", x);
        printf("\n");
        printf("packed full:");
        for (float x : pg) printf(" %.5f", x);
        printf("\n");
    }

    // dump the states scratch: all (T+1)*HB slices, labeled by (t, head)
    {
        std::vector<float> sc = t_get(states);
        const int64_t S2 = S*S, HB = H*B;
        const int64_t h0 = 0;
        // layout: [alpha T*S*HB][vsum/delta/dd 3*T*S*HB][dstate_out S2*HB][dS T*S2*HB][states (T+1)*S2*HB]
        const int64_t alpha_base  = 0;
        const int64_t states_base = alpha_base + T*S*HB + 3*T*S*HB + S2*HB + T*S2*HB;
        for (int64_t slice = 0; slice < (T+1)*HB; ++slice) {
            const int64_t t = slice / HB - 1;
            const int64_t hh = slice % HB;
            printf("slice %2" PRId64 " (t=%2" PRId64 ", h=%" PRId64 "):", slice, t, hh);
            for (int64_t z = 0; z < S2 && z < 4; ++z) {
                printf(" %.6f", sc[states_base + slice*S2 + z]);
            }
            printf("\n");
        }
        for (int64_t t = 0; t < T; ++t) {
            printf("alpha[t=%2" PRId64 ",h0]:", t);
            for (int64_t i = 0; i < S && i < 4; ++i) {
                printf(" %.6f", sc[alpha_base + (t*HB + h0)*S + i]);
            }
            printf("\n");
        }
    }

    const bool nofd = argc > 8 && strcmp(argv[8], "nofd") == 0;
    if (nofd) {
        printf("nofd: skipping finite differences\n");
        ggml_backend_free(g_backend);
        ggml_free(ctx);
        return 0;
    }

    const float eps = 1e-3f;
    auto fd = [&](struct ggml_tensor * t, int64_t i) {
        std::vector<float> x0 = t_get(t);
        std::vector<float> xu = x0, xd = x0;
        xu[i] = x0[i] + eps; xd[i] = x0[i] - eps;
        t_set(t, xu);
        double fp = loss_of(ctx, gf, out, grad);
        t_set(t, xd);
        double fm = loss_of(ctx, gf, out, grad);
        t_set(t, x0);
        return (float) ((fp - fm) / (2.0 * eps));
    };

    printf("fd q:");   for (int64_t i = 0; i < nq; ++i) printf(" %.6f", fd(q, i));
    printf("\nfd k:");  for (int64_t i = 0; i < nk; ++i) printf(" %.6f", fd(k, i));
    printf("\nfd v:");  for (int64_t i = 0; i < nv; ++i) printf(" %.6f", fd(v, i));
    printf("\nfd g:");  for (int64_t i = 0; i < ng; ++i) printf(" %.6f", fd(g, i));
    printf("\nfd b:");  for (int64_t i = 0; i < nb; ++i) printf(" %.6f", fd(beta, i));
    printf("\nfd s:");  for (int64_t i = 0; i < ns; ++i) printf(" %.6f", fd(state, i));
    printf("\n");

    ggml_backend_free(g_backend);
    ggml_free(ctx);
    return 0;
}
