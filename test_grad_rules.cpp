// Finite-difference validation for the newly added ggml backward rules
// (SIGMOID / CONCAT / PAD / FILL / DIAG / TRI / CUMSUM / SOLVE_TRI).
//
// Mirrors the eval_grad harness of tests/test-backend-ops.cpp but standalone,
// CPU backend only, loose tolerance (smoke test - the durable regression tests
// live in test-backend-ops.cpp).
//
// Build (from repo root of the fork):
//   g++ -std=c++17 -I ggml/include -I ggml/src \
//       test_grad_rules.cpp build-cpu/ggml/src/ggml.a build-cpu/ggml/src/ggml-base.a \
//       build-cpu/ggml/src/ggml-cpu.a -o test_grad_rules.exe

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct case_result {
    const char * name;
    bool         ok;
    double       max_err;
    std::string  detail;
};

static int g_failures = 0;

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

typedef struct ggml_tensor * (*build_fn_t)(struct ggml_context * ctx);

static std::vector<float> tensor_to_float(struct ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    GGML_ASSERT(t->buffer && ggml_backend_buffer_is_host(t->buffer));
    // element-wise read: handles strided views correctly (memcpy of ggml_nbytes
    // would read the padding gaps of non-contiguous tensors)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = ggml_get_f32_1d(t, (int) i);
    }
    return out;
}

static void init_params_random(struct ggml_context * ctx, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) {
            continue;
        }
        std::vector<float> v(ggml_nelements(t));
        for (auto & x : v) { x = dist(rng); }
        memcpy(t->data, v.data(), ggml_nbytes(t));
    }
}

// runs one grad test; build_fn creates the graph and must return the (f32) output
static bool run_grad_case(const char * name, build_fn_t build_fn,
                          double tol = 2e-2, float eps = 1e-2f, unsigned seed = 42) {
    struct ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead()*256 + 2*ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);

    struct ggml_tensor * out = build_fn(ctx);

    const bool fwd_only = getenv("FWD_ONLY") != NULL;
    const bool debug_dump = getenv("DUMP") != NULL;

    if (out->type != GGML_TYPE_F32 || !ggml_is_scalar(out)) {
        fprintf(stderr, "[FAIL] %s: output must be a scalar f32\n", name);
        ggml_free(ctx);
        return false;
    }
    ggml_set_loss(out);

    ggml_build_forward_expand(gf, out);
    ggml_graph_cpy(gf, gb);
    if (!fwd_only) {
        ggml_build_backward_expand(ctx, gb, nullptr);
    }

    ggml_backend_t backend = ggml_backend_cpu_init();

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng(seed);
    init_params_random(ctx, rng);

    ggml_graph_reset(gb);

    ggml_status status = ggml_backend_graph_compute(backend, gf);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);

    if (debug_dump) {
        printf("=== %s forward dump ===\n", name);
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            printf("%-16s op=%-12s ne=[%lld,%lld,%lld,%lld] flags=%x\n", t->name[0] ? t->name : "(anon)",
                   ggml_op_name(t->op), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], t->flags);
            if (t->buffer && ggml_backend_buffer_is_host(t->buffer) && t->type == GGML_TYPE_F32) {
                const int64_t n = ggml_nelements(t);
                std::vector<float> v = tensor_to_float(t);
                printf("  data:");
                for (int64_t i = 0; i < n && i < 24; ++i) { printf(" %.4f", (double)v[i]); }
                printf("\n");
            }
        }
        if (fwd_only) {
            printf("[FWD-ONLY] %s survived forward\n", name);
            ggml_backend_buffer_free(buf);
            ggml_backend_free(backend);
            ggml_free(ctx);
            return true;
        }
    }

    if (fwd_only) {
        printf("[FWD-ONLY] %s survived forward\n", name);
        ggml_backend_buffer_free(buf);
        ggml_backend_free(backend);
        ggml_free(ctx);
        return true;
    }

    status = ggml_backend_graph_compute(backend, gb);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);

    if (debug_dump) {
        printf("=== %s grads dump ===\n", name);
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) continue;
            struct ggml_tensor * gr = ggml_graph_get_grad(gb, t);
            if (gr && gr->buffer && ggml_backend_buffer_is_host(gr->buffer) && gr->type == GGML_TYPE_F32) {
                const int64_t n = ggml_nelements(gr);
                std::vector<float> v = tensor_to_float(gr);
                printf("grad of %-10s:", t->name[0] ? t->name : "(anon)");
                for (int64_t i = 0; i < n && i < 24; ++i) { printf(" %.4f", (double)v[i]); }
                printf("\n");
            }
        }
    }

    bool ok = true;
    double max_err = 0.0;
    std::string detail;

    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) {
            continue;
        }
        const int64_t ne = ggml_nelements(t);

        std::vector<float> ga(ne, 0.0f);
        struct ggml_tensor * grad = ggml_graph_get_grad(gb, t);
        if (grad) {
            ga = tensor_to_float(grad);
        }

        for (int64_t i = 0; i < ne; ++i) {
            if (!std::isfinite(ga[i])) {
                ok = false;
                detail = "non-finite analytic grad";
                break;
            }
        }
        if (!ok) { break; }

        std::vector<float> gn(ne, 0.0f);
        std::vector<float> x0 = tensor_to_float(t);

        for (int64_t i = 0; i < ne; ++i) {
            const float xiu = x0[i] + eps;
            const float xid = x0[i] - eps;
            float fu, fd;

            ggml_backend_tensor_set(t, &xiu, i*sizeof(float), sizeof(float));
            status = ggml_backend_graph_compute(backend, gf);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, &fu, 0, ggml_nbytes(out));

            ggml_backend_tensor_set(t, &xid, i*sizeof(float), sizeof(float));
            status = ggml_backend_graph_compute(backend, gf);
            GGML_ASSERT(status == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, &fd, 0, ggml_nbytes(out));

            gn[i] = (fu - fd) / (2.0f*eps);
        }
        ggml_backend_tensor_set(t, x0.data(), 0, ggml_nbytes(t));

        if (debug_dump) {
            printf("param %-10s analytic:", t->name[0] ? t->name : "(anon)");
            for (int64_t i = 0; i < ne && i < 24; ++i) { printf(" %.4f", (double)ga[i]); }
            printf("\nparam %-10s numeric:", t->name[0] ? t->name : "(anon)");
            for (int64_t i = 0; i < ne && i < 24; ++i) { printf(" %.4f", (double)gn[i]); }
            printf("\n");
        }

        for (int64_t i = 0; i < ne; ++i) {
            const double denom = std::max(1e-6, std::abs((double)gn[i]));
            const double err = std::abs((double)ga[i] - (double)gn[i]) / denom;
            if (err > max_err) { max_err = err; }
            if (err > tol) {
                if (detail.empty()) {
                    char tmp[256];
                    snprintf(tmp, sizeof(tmp), "elem %lld: analytic=%.6f numeric=%.6f err=%.4f",
                             (long long)i, (double)ga[i], (double)gn[i], err);
                    detail = tmp;
                }
                ok = false;
            }
        }
    }

    printf("[%s] %-24s max_rel_err=%.3e %s\n", ok ? "PASS" : "FAIL", name, max_err, detail.c_str());
    if (!ok) { g_failures++; }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// test graphs
// ---------------------------------------------------------------------------

static struct ggml_tensor * new_param(struct ggml_context * ctx, std::initializer_list<int64_t> ne) {
    int64_t ne4[4] = {1, 1, 1, 1};
    int d = 0;
    for (int64_t v : ne) { ne4[d++] = v; }
    struct ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne4);
    ggml_set_param(t);
    return t;
}

// out = sum(sigmoid(a) * w)
static struct ggml_tensor * build_sigmoid(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {4, 3});
    struct ggml_tensor * w = new_param(ctx, {4, 3});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_sigmoid(ctx, a), w));
}

// out = sum(concat(a, b, 0) * w)
static struct ggml_tensor * build_concat_dim0(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {3, 2});
    struct ggml_tensor * b = new_param(ctx, {2, 2});
    struct ggml_tensor * w = new_param(ctx, {5, 2});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_concat(ctx, a, b, 0), w));
}

// out = sum(concat(a, b, 1) * w)
static struct ggml_tensor * build_concat_dim1(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {3, 2});
    struct ggml_tensor * b = new_param(ctx, {3, 1});
    struct ggml_tensor * w = new_param(ctx, {3, 3});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_concat(ctx, a, b, 1), w));
}

// out = sum(pad(a, 2, 1, 0, 0) * w)
static struct ggml_tensor * build_pad(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {3, 2});
    struct ggml_tensor * w = new_param(ctx, {5, 3});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_pad(ctx, a, 2, 1, 0, 0), w));
}

// out = sum(pad_ext(a, lp0=1, rp0=2) * w)  (left padding branch)
static struct ggml_tensor * build_pad_ext_lp(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {3, 2});
    struct ggml_tensor * w = new_param(ctx, {6, 2});
    struct ggml_tensor * p = ggml_pad_ext(ctx, a, 1, 2, 0, 0, 0, 0, 0, 0);
    return ggml_sum(ctx, ggml_mul(ctx, p, w));
}

// out = sum(a * fill(b, c))  -> grad(b) must be 0 (noop), grad(a) = c
static struct ggml_tensor * build_fill_noop(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {4, 2});
    struct ggml_tensor * b = new_param(ctx, {4, 2});
    struct ggml_tensor * f = ggml_fill(ctx, b, 2.5f);
    return ggml_sum(ctx, ggml_mul(ctx, a, f));
}

// out = sum(diag(v) * w), v is [n, 1, 1, 1]
static struct ggml_tensor * build_diag(struct ggml_context * ctx) {
    struct ggml_tensor * v = new_param(ctx, {3, 1});
    struct ggml_tensor * w = new_param(ctx, {3, 3});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_diag(ctx, v), w));
}

// out = sum(tri(m, LOWER_DIAG) * w)
static struct ggml_tensor * build_tri(struct ggml_context * ctx) {
    struct ggml_tensor * m = new_param(ctx, {4, 4});
    struct ggml_tensor * w = new_param(ctx, {4, 4});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_tri(ctx, m, GGML_TRI_TYPE_LOWER_DIAG), w));
}

// out = sum(cumsum(x) * w)
static struct ggml_tensor * build_cumsum(struct ggml_context * ctx) {
    struct ggml_tensor * x = new_param(ctx, {6, 3});
    struct ggml_tensor * w = new_param(ctx, {6, 3});
    return ggml_sum(ctx, ggml_mul(ctx, ggml_cumsum(ctx, x), w));
}

// out = sum(ssm_conv(sx, c) * w): validates both packed grads (sx and kernel)
// sx {ncs, d_inner, n_s}, c {d_conv, d_inner}, out {d_inner, n_t, n_s}
static struct ggml_tensor * build_ssm_conv(struct ggml_context * ctx) {
    struct ggml_tensor * sx = new_param(ctx, {5, 3});   // ncs = d_conv-1+n_t = 3-1+3
    struct ggml_tensor * c  = new_param(ctx, {3, 3});   // d_conv=3, d_inner=3
    struct ggml_tensor * w  = new_param(ctx, {3, 3});   // {d_inner, n_t}
    return ggml_sum(ctx, ggml_mul(ctx, ggml_ssm_conv(ctx, sx, c), w));
}

// out = sum(solve_tri(lhs, b) * w) with lhs = tri(m, LOWER) + I (unit diagonal)
// solve_tri contract: A [n, n], B [k, n] (ne[1] holds the A dimension)
static struct ggml_tensor * build_solve_tri(struct ggml_context * ctx) {
    struct ggml_tensor * m = new_param(ctx, {4, 4});
    struct ggml_tensor * b = new_param(ctx, {3, 4});
    struct ggml_tensor * w = new_param(ctx, {3, 4});

    struct ggml_tensor * eye = ggml_diag(ctx, ggml_fill(ctx, ggml_view_1d(ctx, m, 4, 0), 1.0f));
    struct ggml_tensor * lhs = ggml_add(ctx, ggml_tri(ctx, m, GGML_TRI_TYPE_LOWER), eye);
    struct ggml_tensor * x   = ggml_solve_tri(ctx, lhs, b, true, true, false);
    return ggml_sum(ctx, ggml_mul(ctx, x, w));
}

// composite: concat -> pad -> cumsum chain + mul_mat -> tri -> solve_tri chain
// + sigmoid used twice (grad accumulation across paths)
static struct ggml_tensor * build_composite(struct ggml_context * ctx) {
    struct ggml_tensor * a = new_param(ctx, {4, 2});   // feeds concat chain, mul_mat and sigmoid
    struct ggml_tensor * b = new_param(ctx, {4, 2});
    struct ggml_tensor * v = new_param(ctx, {2, 2});
    struct ggml_tensor * w = new_param(ctx, {10, 2});
    struct ggml_tensor * u2 = new_param(ctx, {2, 2});  // weights for the solve branch
    struct ggml_tensor * u4 = new_param(ctx, {4, 2});  // weights for the sigmoid branch

    // chain 1: concat -> pad -> cumsum -> weighted sum
    struct ggml_tensor * c = ggml_concat(ctx, a, b, 0);          // [6, 2]
    struct ggml_tensor * p = ggml_pad(ctx, c, 2, 0, 0, 0);       // [8, 2]
    struct ggml_tensor * g = ggml_cumsum(ctx, p);
    struct ggml_tensor * s1 = ggml_sum(ctx, ggml_mul(ctx, g, w));

    // chain 2: mul_mat -> tri -> lhs -> solve_tri -> weighted sum
    struct ggml_tensor * m  = ggml_mul_mat(ctx, a, b);           // [2, 2]
    struct ggml_tensor * t  = ggml_tri(ctx, m, GGML_TRI_TYPE_LOWER);
    struct ggml_tensor * eye = ggml_diag(ctx, ggml_fill(ctx, ggml_view_1d(ctx, m, 2, 0), 1.0f));
    struct ggml_tensor * lhs = ggml_add(ctx, t, eye);
    struct ggml_tensor * x  = ggml_solve_tri(ctx, lhs, v, true, true, false);
    struct ggml_tensor * s2 = ggml_sum(ctx, ggml_mul(ctx, x, u2));

    // chain 3: sigmoid of a (shared param, multi-use)
    struct ggml_tensor * s3 = ggml_sum(ctx, ggml_mul(ctx, ggml_sigmoid(ctx, a), u4));

    return ggml_add(ctx, ggml_add(ctx, s1, s2), s3);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char * only = (argc > 1) ? argv[1] : NULL;
    auto want = [&](const char * n) { return !only || strcmp(only, n) == 0; };

    if (want("sigmoid"))     run_grad_case("sigmoid",     build_sigmoid);
    if (want("concat_dim0")) run_grad_case("concat_dim0", build_concat_dim0);
    if (want("concat_dim1")) run_grad_case("concat_dim1", build_concat_dim1);
    if (want("pad"))         run_grad_case("pad",         build_pad);
    if (want("pad_ext_lp"))  run_grad_case("pad_ext_lp",  build_pad_ext_lp);
    if (want("fill_noop"))   run_grad_case("fill_noop",   build_fill_noop);
    if (want("diag"))        run_grad_case("diag",        build_diag);
    if (want("tri"))         run_grad_case("tri",         build_tri);
    if (want("cumsum"))      run_grad_case("cumsum",      build_cumsum);
    if (want("ssm_conv"))    run_grad_case("ssm_conv",    build_ssm_conv, 4e-2, 1e-2f);
    if (want("solve_tri"))   run_grad_case("solve_tri",   build_solve_tri, 1e-1, 1e-3f);
    if (want("composite"))   run_grad_case("composite",   build_composite, 1e-1, 1e-3f);

    printf("\n%s: %d failure(s)\n", g_failures == 0 ? "ALL PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
