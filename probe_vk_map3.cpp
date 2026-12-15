// map3: no direct data read. tensor_get only, plus print the subbuffer offsets via
// the instrumented dispatch (GGML_VK_SSM_DBG). Also try: after compute+synchronize,
// use ggml_backend_tensor_get — does it return the right values? (tiny3 showed w
// correct, x zero). The question: does tensor_get SYNC and read the dst correctly?
// tiny3's tensor_get DID return w correct — so get works. x region was zero IN THE
// BUFFER. So the x dispatch truly wrote zeros (or nothing).
//
// Final decisive test: comment out the W dispatch entirely (temporarily) and see if
// x region becomes correct. If yes -> the W dispatch clobbers/interferes with X.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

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
        out.resize(3);
        ggml_backend_tensor_get(packed, out.data(), 0, 3*sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };
    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_t be_vk  = ggml_backend_vk_init(0);
    std::vector<float> o;
    fflush(stdout); printf("cpu:\n"); fflush(stdout); run(be_cpu, o);
    fflush(stdout); printf("  cpu: %.4f %.4f %.4f (expected 22 33 31)\n", o[0], o[1], o[2]); fflush(stdout);
    fflush(stdout); printf("vk:\n"); fflush(stdout); run(be_vk, o);
    fflush(stdout); printf("  vk : %.4f %.4f %.4f\n", o[0], o[1], o[2]); fflush(stdout);
    ggml_backend_free(be_vk); ggml_backend_free(be_cpu);
    return 0;
}
