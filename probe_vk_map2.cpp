// Same as map probe but the direct read uses the Vulkan buffer's host base via
// ggml_backend_buffer_get_base? Not public. Instead: read via tensor_get (which
// syncs) FIRST, then also direct-read — compare. And print packed->data BEFORE
// compute (should be null in no_alloc ctx) and after.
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
    struct ggml_init_params pp = { ggml_tensor_overhead()*256 + ggml_graph_overhead_custom(512, true), NULL, true };
    struct ggml_context * ctx = ggml_init(pp);
    struct ggml_tensor * grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, n_s);
    struct ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
    struct ggml_tensor * c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
    struct ggml_tensor * packed = ggml_ssm_conv_back(ctx, grad, sx, c);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, packed);
    ggml_backend_t be = ggml_backend_vk_init(0);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    fflush(stdout); printf("packed->data before set: %p (buffer=%p)\n", (void*)packed->data, (void*)packed->buffer);
    float dg[2] = {2.0f, 3.0f}, dsx[2] = {5.0f, 7.0f}, dc[1] = {11.0f};
    ggml_backend_tensor_set(grad, dg, 0, sizeof(dg));
    ggml_backend_tensor_set(sx, dsx, 0, sizeof(dsx));
    ggml_backend_tensor_set(c, dc, 0, sizeof(dc));
    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    fflush(stdout); printf("packed->data after compute: %p\n", (void*)packed->data);
    float o[3] = {-1,-1,-1};
    ggml_backend_tensor_get(packed, o, 0, sizeof(o));
    fflush(stdout); printf("tensor_get: %.4f %.4f %.4f (expected 22 33 31)\n", o[0], o[1], o[2]);
    // direct read now (after sync + get)
    float * pd = (float *)packed->data;
    printf("direct: %.4f %.4f %.4f\n", pd[0], pd[1], pd[2]);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return 0;
}
