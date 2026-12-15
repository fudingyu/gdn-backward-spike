// Map the packed dst buffer on the host (UMA) and read it IMMEDIATELY after compute,
// before any tensor_get. Also read grad/sx/c to verify the inputs landed.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

int main(){
    const uint32_t nc = 1, ncs = 2, nr = 1, n_t = 2, n_s = 1;
    auto run = [&](ggml_backend_t be, std::vector<float>& out) {
        struct ggml_init_params pp = { ggml_tensor_overhead()*256 + ggml_graph_overhead_custom(512, true), NULL, true };
        struct ggml_context * ctx = ggml_init(pp);
        struct ggml_tensor * grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, n_s);
        struct ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
        struct ggml_tensor * c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
        struct ggml_tensor * packed = ggml_ssm_conv_back(ctx, grad, sx, c);
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
        ggml_build_forward_expand(gf, packed);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        float dg[2] = {2.0f, 3.0f}, dsx[2] = {5.0f, 7.0f}, dc[1] = {11.0f};
        ggml_backend_tensor_set(grad, dg, 0, sizeof(dg));
        ggml_backend_tensor_set(sx, dsx, 0, sizeof(dsx));
        ggml_backend_tensor_set(c, dc, 0, sizeof(dc));
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        // DIRECT host read of packed->data (UMA), AFTER sync
        float * pd = (float *)packed->data;
        fflush(stdout); printf("  direct packed->data: %.4f %.4f %.4f (ptr=%p)\n", pd[0], pd[1], pd[2], (void*)pd);
        out.resize(3);
        ggml_backend_tensor_get(packed, out.data(), 0, 3*sizeof(float));
        printf("  tensor_get:          %.4f %.4f %.4f\n", out[0], out[1], out[2]);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };
    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_t be_vk  = ggml_backend_vk_init(0);
    std::vector<float> o;
    printf("cpu:\n"); run(be_cpu, o);
    printf("vk:\n");  run(be_vk, o);
    ggml_backend_free(be_vk); ggml_backend_free(be_cpu);
    return 0;
}
