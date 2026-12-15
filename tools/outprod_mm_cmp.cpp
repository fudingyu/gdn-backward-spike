// Compare the two ways of computing the MUL_MAT backward activation gradient:
//   old: ggml_out_prod(A, transpose(dY))
//   new: ggml_mul_mat(cont(transpose(A)), dY)
// Covers contiguous A, a k-padded view of A (k_v > k), batches and f16 weights.
// Usage: outprod_mm_cmp [cpu|vk]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_t g_backend = nullptr;

static std::vector<float> t_get_f32(struct ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> v(n);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < n; ++i) v[i] = ggml_fp16_to_fp32(h[i]);
    } else {
        ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
    }
    return v;
}

static void t_set_f32(struct ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = ggml_fp32_to_fp16(v[i]);
        ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
    }
}

// m: contraction (A->ne1 == dY->ne1), k: A->ne0 (output), n: dY->ne0 (tokens)
static int run_case(enum ggml_type type_a, int64_t m, int64_t n, int64_t k, int64_t k_v, int64_t bs0, int64_t bs1, bool fill_all) {
    struct ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    const int64_t k_phys = k_v == 0 ? k : k_v;
    struct ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, k_phys, m, bs0, bs1);
    ggml_set_name(base, "base");
    struct ggml_tensor * a = base;
    if (k_v != 0) {
        a = ggml_view_4d(ctx, base, k, m, bs0, bs1, base->nb[1], base->nb[2], base->nb[3], 0);
        ggml_set_name(a, "a_view");
    }
    struct ggml_tensor * dy = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, m, n, bs0, bs1);
    ggml_set_name(dy, "dy");

    struct ggml_tensor * a_t  = ggml_cont(ctx, ggml_transpose(ctx, a));          // [m, k]
    struct ggml_tensor * mm   = ggml_mul_mat(ctx, a_t, dy);                      // [k, n]
    ggml_set_name(mm, "mm");
    struct ggml_tensor * op   = ggml_out_prod(ctx, a, ggml_transpose(ctx, dy));  // [k, n]
    ggml_set_name(op, "op");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
    if (!buf) { printf("alloc failed\n"); return 1; }

    {
        std::vector<float> h(ggml_nelements(base));
        for (int64_t i = 0; i < (int64_t) h.size(); ++i) h[i] = 0.1f + 0.9f*sinf(0.37f*(float)i);
        if (type_a == GGML_TYPE_F16) {
            for (auto & x : h) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
        }
        t_set_f32(base, h);
        if (!fill_all && k_v != 0 && type_a == GGML_TYPE_F32) {
            // poison the padding with a distinctive value
            for (int64_t i3 = 0; i3 < bs1; ++i3) {
                for (int64_t i1 = 0; i1 < m; ++i1) {
                    for (int64_t i0 = k; i0 < k_phys; ++i0) {
                        float p = 1234.0f;
                        size_t off = i3*base->nb[3] + i1*base->nb[1] + i0*base->nb[0];
                        ggml_backend_tensor_set(base, &p, off, sizeof(float));
                    }
                }
            }
        }
        std::vector<float> h2(ggml_nelements(dy));
        for (int64_t i = 0; i < (int64_t) h2.size(); ++i) h2[i] = 0.3f + 0.7f*sinf(0.9f*(float)i + 0.4f);
        t_set_f32(dy, h2);
    }

    auto gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);
    ggml_build_forward_expand(gf, op);
    ggml_backend_graph_compute(g_backend, gf);

    std::vector<float> vmm = t_get_f32(mm), vop = t_get_f32(op);
    double maxd = 0.0;
    int64_t imax = -1;
    bool nan = false;
    for (size_t i = 0; i < vmm.size(); ++i) {
        if (std::isnan(vmm[i]) || std::isnan(vop[i])) nan = true;
        double d = std::fabs((double) vmm[i] - (double) vop[i]);
        if (d > maxd) { maxd = d; imax = (int64_t) i; }
    }
    // double reference for the first batch (only for contiguous a: reading a padded view
    // as if it were contiguous would mix the padding into the logical data)
    double ref_maxd = 0.0, ref_max = 0.0, mm_maxd = 0.0;
    if (bs0*bs1 == 1 && k_v == 0) {
        std::vector<float> ha = t_get_f32(a), hdy = t_get_f32(dy);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < k; ++i) {
                double s = 0.0;
                for (int64_t l = 0; l < m; ++l) s += (double) ha[i + l*k] * (double) hdy[l + j*m];
                ref_maxd = std::max(ref_maxd, std::fabs(s - (double) vop[i + j*k]));
                mm_maxd  = std::max(mm_maxd,  std::fabs(s - (double) vmm[i + j*k]));
                ref_max  = std::max(ref_max, std::fabs(s));
            }
        }
    }
    printf("a=%-4s m=%lld n=%lld k=%lld k_v=%lld bs=[%lld,%lld]: max|mm-op|=%.6g |op-f64|=%.3g |mm-f64|=%.3g max|f64|=%.3g nan=%d\n",
           ggml_type_name(type_a), (long long) m, (long long) n, (long long) k, (long long) k_v,
           (long long) bs0, (long long) bs1, maxd, ref_maxd, mm_maxd, ref_max, (int) nan);
    const bool bad = nan || (ref_max > 0 && (ref_maxd > 1e-2*ref_max || mm_maxd > 1e-2*ref_max));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    const bool use_vk = argc > 1 && strcmp(argv[1], "vk") == 0;
    g_backend = use_vk ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!g_backend) { printf("no backend\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(g_backend));

    int fails = 0;
    fails += run_case(GGML_TYPE_F32, 1056, 1,   128,  0,    1, 1, true);   // plain, n=1 (matvec)
    fails += run_case(GGML_TYPE_F32, 1056, 1,   128,  2112, 1, 1, true);   // padded view, n=1
    fails += run_case(GGML_TYPE_F32, 1056, 1,   128,  0,    1, 3, true);   // batched
    fails += run_case(GGML_TYPE_F32, 1056, 1,   128,  2112, 1, 3, true);   // padded + batched
    fails += run_case(GGML_TYPE_F32, 1024, 256, 1024, 0,    1, 1, true);   // realistic training shape
    fails += run_case(GGML_TYPE_F16, 1024, 256, 1024, 0,    1, 1, true);   // f16 weight, f32 grad
    fails += run_case(GGML_TYPE_F16, 3584, 256, 1024, 0,    1, 1, true);   // down projection dX
    fails += run_case(GGML_TYPE_F16, 1024, 256, 3584, 0,    1, 1, true);   // up projection dX
    fails += run_case(GGML_TYPE_F16, 1024, 1,   1024, 0,    1, 1, true);   // matvec f16

    printf("%d failing case(s)\n", fails);
    ggml_backend_free(g_backend);
    return fails != 0;
}
