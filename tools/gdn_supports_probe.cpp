// Query ggml_backend_supports_op for the fused GDN backward ops on real Qwen3.5 shapes.
// Usage: gdn_supports_probe [S Hq Hv T B K]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    const int64_t S  = argc > 1 ? atoll(argv[1]) : 128;
    const int64_t Hq = argc > 2 ? atoll(argv[2]) : 16;
    const int64_t Hv = argc > 3 ? atoll(argv[3]) : 16;
    const int64_t T  = argc > 4 ? atoll(argv[4]) : 256;
    const int64_t B  = argc > 5 ? atoll(argv[5]) : 1;
    const int64_t K  = argc > 6 ? atoll(argv[6]) : 1;

    struct ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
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

    ggml_backend_t vk = ggml_backend_vk_init(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!vk) { printf("no vulkan backend\n"); return 1; }

    auto out = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
    auto st  = ggml_gated_delta_net_back_states(ctx, q, k, v, g, beta, state, K);
    auto bk  = ggml_gated_delta_net_back(ctx, q, k, v, g, beta, state, grad, st, K);

    printf("config S=%lld Hq=%lld Hv=%lld T=%lld B=%lld K=%lld\n",
           (long long)S, (long long)Hq, (long long)Hv, (long long)T, (long long)B, (long long)K);
    printf("  forward        vk=%d cpu=%d\n", ggml_backend_supports_op(vk, out),  ggml_backend_supports_op(cpu, out));
    printf("  back_states    vk=%d cpu=%d\n", ggml_backend_supports_op(vk, st),   ggml_backend_supports_op(cpu, st));
    printf("  back           vk=%d cpu=%d\n", ggml_backend_supports_op(vk, bk),   ggml_backend_supports_op(cpu, bk));

    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    return 0;
}
