// Decisive test: build a backward graph whose ONLY compute node is SSM_CONV_BACK
// (no REPEAT, no VIEWs) by constructing the packed tensor directly and computing it.
// If Vulkan still writes zeros, the bug is inside the two dispatches themselves.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

int main(){
    const int64_t nc = 3, ncs = 10, nr = 8, ns = 2;
    const int64_t nt = ncs - nc + 1;

    std::vector<float> dgrad(nr*nt*ns), dsx(ncs*nr*ns), dc(nc*nr);
    srand(11);
    for (auto & v : dgrad) v = ((rand()%2000)-1000)/500.0f;
    for (auto & v : dsx) v = ((rand()%2000)-1000)/500.0f;
    for (auto & v : dc) v = ((rand()%2000)-1000)/500.0f;

    auto run = [&](ggml_backend_t be, std::vector<float>& out) {
        // fresh context per backend: a tensor can only be bound to one backend buffer
        struct ggml_init_params pp = { ggml_tensor_overhead()*256 + ggml_graph_overhead_custom(512, true), NULL, true };
        struct ggml_context * ctx = ggml_init(pp);
        struct ggml_tensor * grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, nt, ns);
        struct ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, ns);
        struct ggml_tensor * c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
        struct ggml_tensor * packed = ggml_ssm_conv_back(ctx, grad, sx, c);
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
        ggml_build_forward_expand(gf, packed);
        printf("graph nodes=%d\n", ggml_graph_n_nodes(gf));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(grad, dgrad.data(), 0, dgrad.size()*sizeof(float));
        ggml_backend_tensor_set(sx, dsx.data(), 0, dsx.size()*sizeof(float));
        ggml_backend_tensor_set(c, dc.data(), 0, dc.size()*sizeof(float));
        ggml_backend_graph_compute(be, gf);
        out.resize(ggml_nelements(packed));
        ggml_backend_tensor_get(packed, out.data(), 0, out.size()*sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_t be_vk  = ggml_backend_vk_init(0);
    std::vector<float> out_cpu, out_vk;
    run(be_cpu, out_cpu);
    run(be_vk, out_vk);

    int64_t region_x = ncs*nr*ns;
    printf("region_x=%lld total=%lld\n", (long long)region_x, (long long)out_cpu.size());
    printf("grad_sx cpu[0..7]:"); for (int i=0;i<8;i++) printf(" %.3f", out_cpu[i]); printf("\n");
    printf("grad_sx vk [0..7]:"); for (int i=0;i<8;i++) printf(" %.3f", out_vk[i]); printf("\n");
    printf("grad_w  cpu:"); for (int i=0;i<nc*nr;i++) printf(" %.3f", out_cpu[region_x+i]); printf("\n");
    printf("grad_w  vk :"); for (int i=0;i<nc*nr;i++) printf(" %.3f", out_vk[region_x+i]); printf("\n");
    int bad = 0; double maxd = 0;
    for (size_t i = 0; i < out_cpu.size(); i++) {
        double d = fabs((double)out_cpu[i]-(double)out_vk[i]);
        if (d > 1e-4) bad++;
        if (d > maxd) maxd = d;
    }
    printf("bad=%d maxdiff=%.6g\n", bad, maxd);

    ggml_backend_free(be_vk); ggml_backend_free(be_cpu);
    return 0;
}
