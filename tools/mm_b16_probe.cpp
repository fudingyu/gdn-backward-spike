// Reproduce the training-graph mul_mat corruption outside the training graph:
//   dst = mul_mat(src0 F16 [K,M], src1 F32 [K,N]) with GGML_PREC_F32, |src1| > 65504.
// The training dx path builds exactly this op (transposed F16 weight x F32 grad, prec F32).
// Subtests sweep B magnitudes and prec settings; the CPU backend provides the reference.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static std::vector<float> run_mm(ggml_backend_t be, int64_t K, int64_t M, int64_t N,
        const std::vector<float> & a_f32, const std::vector<float> & b, ggml_prec prec,
        bool a_f16, bool * used_finite) {
    struct ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * ta = ggml_new_tensor_2d(ctx, a_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, K, M);
    struct ggml_tensor * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * mm = ggml_mul_mat(ctx, ta, tb);
    if (prec != GGML_PREC_UNDEFINED) {
        ggml_prec_set_acc(mm, prec);
    }
    ggml_set_name(mm, "mm_test");
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, mm);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (a_f16) {
        // convert the f32 host data to f16 on the fly
        std::vector<uint16_t> ah(a_f32.size());
        for (size_t i = 0; i < a_f32.size(); ++i) {
            ah[i] = ggml_fp32_to_fp16(a_f32[i]);
        }
        ggml_backend_tensor_set(ta, ah.data(), 0, ah.size() * sizeof(uint16_t));
    } else {
        ggml_backend_tensor_set(ta, a_f32.data(), 0, a_f32.size() * sizeof(float));
    }
    ggml_backend_tensor_set(tb, b.data(), 0, b.size() * sizeof(float));

    const enum ggml_status ec = ggml_backend_graph_compute(be, gf);
    if (ec != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "  compute failed: %s\n", ggml_status_to_string(ec));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        *used_finite = false;
        return {};
    }

    std::vector<float> out(ggml_nelements(mm));
    ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    *used_finite = true;
    return out;
}

static void check(const char * tag, const std::vector<float> & out, const std::vector<float> & ref) {
    if (out.empty()) {
        printf("  %-46s compute failed\n", tag);
        return;
    }
    int64_t n_nan = 0, n_inf = 0;
    double maxd = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::isnan(out[i])) { n_nan++; continue; }
        if (std::isinf(out[i])) { n_inf++; continue; }
        const double dd = std::fabs((double) out[i] - (double) ref[i]);
        if (dd > maxd) maxd = dd;
    }
    printf("  %-46s n=%zu nan=%lld inf=%lld max|d|vs_cpu=%.4g\n", tag, out.size(),
           (long long) n_nan, (long long) n_inf, maxd);
}

int main() {
    const int64_t K = 1024, M = 3584, N = 256;
    printf("shape: mul_mat(A[%lld,%lld] %s, B[%lld,%lld] f32)  (training dx shape)\n",
           (long long) K, (long long) M, "f16/f32", (long long) K, (long long) N);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t vk  = ggml_backend_vk_init(0);
    if (!vk) { fprintf(stderr, "no vulkan\n"); return 1; }

    // A: small f16-scale weights
    std::vector<float> a(K * M);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = ((int) (i * 1103515241u >> 16) % 2000 - 1000) / 100000.0f; // +-0.01
    }

    // B variants: small, moderate (6e4, just under f16 max), over (1.4e5 like the ramp)
    std::vector<float> b_small(K * N), b_60k(K * N), b_140k(K * N);
    for (size_t i = 0; i < b_small.size(); ++i) {
        const float v = ((int) (i * 2654435761u >> 16) % 4000 - 2000) / 2000.0f;
        b_small[i] = v * 100.0f;        // +-100
        b_60k[i]   = v * 60000.0f;      // +-60000 (f16-safe)
        b_140k[i]  = v * 140000.0f;     // +-140000 (EXCEEDS f16 max)
    }

    struct { const char * name; std::vector<float> * b; } cases[] = {
        { "B ~1e2  (f16-safe)",       &b_small },
        { "B ~6e4  (just under f16 max)", &b_60k },
        { "B ~1.4e5 (exceeds f16 max)",   &b_140k },
    };

    // scaled-B mechanism check: out = 4096 * mul_mat(A, B/4096) vs cpu mul_mat(A, B)
    {
        printf("case scaled-B (B~1.4e5, prescale 2^-12):\n");
        bool ok = false;
        std::vector<float> ref = run_mm(cpu, K, M, N, a, b_140k, GGML_PREC_F32, false, &ok);
        std::vector<float> b_scaled(b_140k.size());
        for (size_t i = 0; i < b_scaled.size(); ++i) b_scaled[i] = b_140k[i] / 4096.0f;
        std::vector<float> o = run_mm(vk, K, M, N, a, b_scaled, GGML_PREC_F32, true, &ok);
        if (!o.empty()) {
            for (size_t i = 0; i < o.size(); ++i) o[i] *= 4096.0f;
            check("vk f16A f32B prec=F32 scaled", o, ref);
        }
    }

    for (auto & c : cases) {
        printf("case %s:\n", c.name);
        bool ok = false;
        std::vector<float> ref = run_mm(cpu, K, M, N, a, *c.b, GGML_PREC_F32, false, &ok);
        if (!ok) { printf("  cpu ref failed\n"); continue; }

        std::vector<float> o1 = run_mm(vk, K, M, N, a, *c.b, GGML_PREC_F32, true, &ok);
        check("vk f16A f32B prec=F32", o1, ref);
        std::vector<float> o2 = run_mm(vk, K, M, N, a, *c.b, GGML_PREC_UNDEFINED, true, &ok);
        check("vk f16A f32B prec=UNDEF", o2, ref);
        std::vector<float> o3 = run_mm(vk, K, M, N, a, *c.b, GGML_PREC_F32, false, &ok);
        check("vk f32A f32B prec=F32", o3, ref);
    }

    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    return 0;
}
