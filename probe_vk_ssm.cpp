// Vulkan SSM_CONV_BACK numerical probe: compare Vulkan vs CPU grad_sx/grad_c.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

int main(int argc, char** argv){
    const int64_t nc  = argc > 1 ? atoll(argv[1]) : 3;   // d_conv
    const int64_t ncs = argc > 2 ? atoll(argv[2]) : 10;  // d_conv-1+n_t
    const int64_t nr  = argc > 3 ? atoll(argv[3]) : 8;   // d_inner
    const int64_t ns  = argc > 4 ? atoll(argv[4]) : 2;   // n_s
    const int64_t nt  = ncs - nc + 1;

    // build graph on CPU context, compute on both backends
    struct ggml_init_params params = { ggml_tensor_overhead()*256 + ggml_graph_overhead_custom(512, true), NULL, true };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * sx = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ncs, nr, ns, 1);
    struct ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
    ggml_set_param(sx); ggml_set_param(c);
    ggml_set_name(sx, "sx"); ggml_set_name(c, "c");

    // random init
    std::vector<float> dsx(ggml_nelements(sx)), dc(ggml_nelements(c));
    srand(7);
    for (auto & v : dsx) v = ((rand()%2000)-1000)/500.0f;
    for (auto & v : dc) v = ((rand()%2000)-1000)/500.0f;

    struct ggml_tensor * y  = ggml_ssm_conv(ctx, sx, c);
    struct ggml_tensor * out = ggml_sum(ctx, y);
    ggml_set_loss(out);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, out);
    ggml_graph_cpy(gf, gb);
    ggml_build_backward_expand(ctx, gb, nullptr);

    // find the SSM_CONV_BACK node and its grad tensors
    struct ggml_tensor * packed = nullptr;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->op == GGML_OP_SSM_CONV_BACK) { packed = t; break; }
    }
    if (!packed) { printf("no SSM_CONV_BACK node\n"); return 1; }
    printf("packed ne=[%lld,%lld,%lld,%lld] nb=[%lld,%lld,%lld,%lld] els=%lld\n",
        (long long)packed->ne[0],(long long)packed->ne[1],(long long)packed->ne[2],(long long)packed->ne[3],
        (long long)packed->nb[0],(long long)packed->nb[1],(long long)packed->nb[2],(long long)packed->nb[3],
        (long long)ggml_nelements(packed));

    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_t be_vk  = ggml_backend_vk_init(0);
    printf("vk init: %p\n", (void*)be_vk);
    if (!be_vk) { printf("vulkan init failed\n"); ggml_backend_free(be_cpu); ggml_free(ctx); return 1; }

    // two separate contexts: a tensor can only be bound to one backend buffer at a time
    auto build = [&](ggml_backend_t be, std::vector<float>& y_out, std::vector<float>& packed_out) {
        struct ggml_init_params pp = { ggml_tensor_overhead()*256 + ggml_graph_overhead_custom(512, true), NULL, true };
        struct ggml_context * c2 = ggml_init(pp);
        struct ggml_tensor * sx2 = ggml_new_tensor_4d(c2, GGML_TYPE_F32, ncs, nr, ns, 1);
        struct ggml_tensor * cc2 = ggml_new_tensor_2d(c2, GGML_TYPE_F32, nc, nr);
        ggml_set_param(sx2); ggml_set_param(cc2);
        struct ggml_tensor * y2 = ggml_ssm_conv(c2, sx2, cc2);
        struct ggml_tensor * o2 = ggml_sum(c2, y2);
        ggml_set_loss(o2);
        struct ggml_cgraph * gf2 = ggml_new_graph_custom(c2, 512, true);
        struct ggml_cgraph * gb2 = ggml_new_graph_custom(c2, 512, true);
        ggml_build_forward_expand(gf2, o2);
        ggml_graph_cpy(gf2, gb2);
        ggml_build_backward_expand(c2, gb2, nullptr);
        struct ggml_tensor * packed2 = nullptr;
        for (struct ggml_tensor * t = ggml_get_first_tensor(c2); t; t = ggml_get_next_tensor(c2, t)) {
            if (t->op == GGML_OP_SSM_CONV_BACK) { packed2 = t; break; }
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c2, be);
        ggml_backend_tensor_set(sx2, dsx.data(), 0, dsx.size()*sizeof(float));
        ggml_backend_tensor_set(cc2,  dc.data(),  0, dc.size()*sizeof(float));
        ggml_graph_reset(gb2);
        ggml_backend_graph_compute(be, gf2);
        ggml_backend_graph_compute(be, gb2);
        y_out.resize(ggml_nelements(y2));
        ggml_backend_tensor_get(y2, y_out.data(), 0, y_out.size()*sizeof(float));
        packed_out.resize(ggml_nelements(packed2));
        ggml_backend_tensor_get(packed2, packed_out.data(), 0, packed_out.size()*sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(c2);
    };

    std::vector<float> y_cpu, packed_cpu, y_vk, packed_vk;
    build(be_cpu, y_cpu, packed_cpu);
    build(be_vk,  y_vk,  packed_vk);

    // compare
    double maxdy = 0, maxdp = 0; int idx_y = -1, idx_p = -1;
    for (size_t i = 0; i < y_cpu.size(); i++) {
        double d = fabs((double)y_cpu[i]-(double)y_vk[i]);
        if (d > maxdy) { maxdy = d; idx_y = (int)i; }
    }
    for (size_t i = 0; i < packed_cpu.size(); i++) {
        double d = fabs((double)packed_cpu[i]-(double)packed_vk[i]);
        if (d > maxdp) { maxdp = d; idx_p = (int)i; }
    }
    printf("nc=%lld ncs=%lld nr=%lld ns=%lld nt=%lld region_x=%lld\n",
        (long long)nc,(long long)ncs,(long long)nr,(long long)ns,(long long)nt,(long long)(ncs*nr*ns));
    printf("y: max|cpu-vk| = %.6g at idx %d (y_cpu=%f y_vk=%f)\n", maxdy, idx_y,
        idx_y>=0?(double)y_cpu[idx_y]:0, idx_y>=0?(double)y_vk[idx_y]:0);
    printf("packed: max|cpu-vk| = %.6g at idx %d\n", maxdp, idx_p);
    if (idx_p >= 0) {
        size_t i = (size_t)idx_p;
        printf("  packed_cpu[%d]=%f packed_vk[%d]=%f\n", idx_p, (double)packed_cpu[i], idx_p, (double)packed_vk[i]);
        printf("  region boundary = %lld (idx < region_x => grad_sx region)\n", (long long)(ncs*nr*ns));
}
    // full region comparison
    int bad_x = 0, bad_w = 0;
    double maxdx = 0, maxdw = 0; int idx_x = -1, idx_w = -1;
    for (int i = 0; i < (int)(ncs*nr*ns); i++) {
        double d = fabs((double)packed_cpu[i]-(double)packed_vk[i]);
        if (d > 1e-4) { bad_x++; if (d > maxdx) { maxdx = d; idx_x = i; } }
    }
    for (int i = (int)(ncs*nr*ns); i < (int)packed_cpu.size(); i++) {
        double d = fabs((double)packed_cpu[i]-(double)packed_vk[i]);
        if (d > 1e-4) { bad_w++; if (d > maxdw) { maxdw = d; idx_w = i; } }
    }
    printf("grad_sx region: bad=%d maxdiff=%.6g idx=%d (cpu=%f vk=%f)\n", bad_x, maxdx, idx_x, idx_x>=0?(double)packed_cpu[idx_x]:0, idx_x>=0?(double)packed_vk[idx_x]:0);
    printf("grad_w  region: bad=%d maxdiff=%.6g idx=%d (cpu=%f vk=%f)\n", bad_w, maxdw, idx_w, idx_w>=0?(double)packed_cpu[idx_w]:0, idx_w>=0?(double)packed_vk[idx_w]:0);
    printf("grad_w cpu:"); for (int i = 0; i < nc*nr; i++) printf(" %.3f", (double)packed_cpu[ncs*nr*ns+i]); printf("\n");
    printf("grad_w vk :"); for (int i = 0; i < nc*nr; i++) printf(" %.3f", (double)packed_vk [ncs*nr*ns+i]); printf("\n");
    printf("grad_sx cpu[0..15]:"); for (int i = 0; i < 16 && i < (int)(ncs*nr*ns); i++) printf(" %.3f", (double)packed_cpu[i]); printf("\n");
    printf("grad_sx vk [0..15]:"); for (int i = 0; i < 16 && i < (int)(ncs*nr*ns); i++) printf(" %.3f", (double)packed_vk[i]); printf("\n");

    ggml_backend_free(be_vk);
    ggml_backend_free(be_cpu);
    ggml_free(ctx);
    printf("DONE\n");
    return 0;
}
