// Validate GGML_OP_SSM_CONV_BACK against a double-precision reference on a backend.
// Usage: ssm_conv_back_cmp [cpu|vk]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int run_case(ggml_backend_t backend, int64_t nc, int64_t ncs, int64_t nr, int64_t n_s) {
    struct ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    const int64_t n_t = ncs - nc + 1;
    auto sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
    auto c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
    auto grad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nr, n_t, n_s);
    auto out  = ggml_ssm_conv_back(ctx, grad, sx, c);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("alloc failed\n"); return 1; }

    const int64_t n_sx = ggml_nelements(sx), n_c = ggml_nelements(c), n_g = ggml_nelements(grad);
    std::vector<float> h_sx(n_sx), h_c(n_c), h_g(n_g);
    for (int64_t i = 0; i < n_sx; ++i) h_sx[i] = 0.1f + 0.8f*sinf(0.31f*(float)i + 0.7f);
    for (int64_t i = 0; i < n_c;  ++i) h_c[i]  = 0.2f + 0.6f*sinf(0.71f*(float)i + 1.3f);
    for (int64_t i = 0; i < n_g;  ++i) h_g[i]  = 0.05f + 0.9f*sinf(0.53f*(float)i + 2.1f);
    ggml_backend_tensor_set(sx, h_sx.data(), 0, n_sx*sizeof(float));
    ggml_backend_tensor_set(c,  h_c.data(),  0, n_c *sizeof(float));
    ggml_backend_tensor_set(grad, h_g.data(), 0, n_g*sizeof(float));

    auto gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));

    // double reference, same formulas as the shaders
    const int64_t region_x = ncs*nr*n_s;
    double max_x = 0.0, max_c = 0.0;
    for (int64_t s = 0; s < n_s; ++s) {
        for (int64_t cch = 0; cch < nr; ++cch) {
            for (int64_t o = 0; o < ncs; ++o) {
                double sum = 0.0;
                for (int64_t i0 = 0; i0 < nc; ++i0) {
                    const int64_t t = o - i0;
                    if (t >= 0 && t < n_t) {
                        sum += (double) h_c[i0 + cch*nc] * (double) h_g[cch + t*nr + s*nr*n_t];
                    }
                }
                double d = std::fabs(sum - (double) got[o + cch*ncs + s*ncs*nr]);
                if (d > max_x) max_x = d;
            }
            for (int64_t i0 = 0; i0 < nc; ++i0) {
                double sum = 0.0;
                for (int64_t t = 0; t < n_t; ++t) {
                    sum += (double) h_sx[(i0 + t) + cch*ncs + s*ncs*nr] * (double) h_g[cch + t*nr + s*nr*n_t];
                }
                double d = std::fabs(sum - (double) got[region_x + i0 + cch*nc]);
                if (d > max_c) max_c = d;
            }
        }
    }
    const double tol = 5e-4 + 5e-6*std::sqrt((double) n_t);
    const bool ok = max_x < tol && max_c < tol;
    printf("nc=%lld ncs=%lld nr=%lld n_s=%lld: max|dgrad_sx|=%.3g max|dgrad_c|=%.3g tol=%.3g [%s]\n",
           (long long) nc, (long long) ncs, (long long) nr, (long long) n_s, max_x, max_c, tol,
           ok ? "OK" : "MISMATCH");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    const bool use_vk = argc > 1 && strcmp(argv[1], "vk") == 0;
    ggml_backend_t backend = use_vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!backend) { printf("no backend\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(backend));

    int fails = 0;
    fails += run_case(backend, 4, 259, 6144, 1);  // real GDN layer shape (n_s=1)
    fails += run_case(backend, 4, 259, 6144, 2);  // batched
    fails += run_case(backend, 4, 11, 8, 2);      // small
    fails += run_case(backend, 4, 7, 5, 1);       // tiny / tail handling
    fails += run_case(backend, 4, 300, 1000, 1);  // rounded workgroup tail
    printf("%d failing case(s)\n", fails);
    ggml_backend_free(backend);
    return fails != 0;
}
