// Replay the fused GDN backward scan on real training-graph inputs and compare the CPU and
// Vulkan implementations. Inputs are dumped by the GGML_DUMP_GDN_DIR hook in ggml-opt.cpp.
//
// Usage: gdn_real_cmp <dumpdir> [S Hq H T B K]
//   q.bin k.bin beta.bin grad.bin scratch.bin are raw f32 tensors of the first
//   GATED_DELTA_NET_BACK node of the training graph (scratch = its BACK_STATES output).
//   v/g/state are only needed for shape checks and are recreated as dummy tensors.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct dims_t {
    int64_t S, Hq, H, T, B, K;
};

static std::vector<float> load_f32(const char * dir, const char * name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "error: missing %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> v(n / (long) sizeof(float));
    if (fread(v.data(), 1, n, f) != (size_t) n) {
        fprintf(stderr, "error: short read %s\n", path);
        exit(1);
    }
    fclose(f);
    return v;
}

static void t_set(struct ggml_tensor * t, const std::vector<float> & v) {
    GGML_ASSERT((int64_t) v.size() == ggml_nelements(t));
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

static std::vector<float> t_get(struct ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

static std::vector<float> run_back(ggml_backend_t be, const dims_t & d,
        const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & beta,
        const std::vector<float> & grad, const std::vector<float> & states,
        const std::vector<float> & vraw, int64_t vnb2) {
    struct ggml_init_params ip = { 64u*1024u*1024u, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    auto mk = [&](int64_t n0, int64_t n1, int64_t n2, int64_t n3, const char * nm) {
        auto t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_name(t, nm);
        return t;
    };
    auto tq = mk(d.S, d.Hq, d.T, d.B, "q");
    auto tk = mk(d.S, d.Hq, d.T, d.B, "k");
    // the training graph keeps v as a strided view; reproduce that layout because the
    // CPU backward recomputes vsum/delta from v while the Vulkan scan reads them from
    // the BACK_STATES scratch
    auto traw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) vraw.size());
    auto tv = ggml_view_4d(ctx, traw, d.S, d.H, d.T, d.B,
            (size_t) d.S*sizeof(float), (size_t) vnb2, (size_t) vnb2*d.T, 0);
    ggml_set_name(tv, "v");
    auto tg = mk(1,   d.H,  d.T, d.B, "g");
    auto tb = mk(1,   d.H,  d.T, d.B, "beta");
    auto ts = mk(d.S, d.S,  d.H, d.B, "state");
    auto tgr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.S*d.H, d.T*d.B + d.K*d.S*d.B);
    ggml_set_name(tgr, "grad");
    auto tst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) states.size());
    ggml_set_name(tst, "states");

    struct ggml_tensor * packed = ggml_gated_delta_net_back(ctx, tq, tk, tv, tg, tb, ts, tgr, tst, d.K);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, packed);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { fprintf(stderr, "error: alloc failed on %s\n", ggml_backend_name(be)); exit(1); }

    t_set(tq, q); t_set(tk, k); t_set(tb, beta); t_set(tgr, grad); t_set(tst, states);
    ggml_backend_tensor_set(traw, vraw.data(), 0, vraw.size() * sizeof(float));
    const enum ggml_status ec = ggml_backend_graph_compute(be, gf);
    if (ec != GGML_STATUS_SUCCESS) { fprintf(stderr, "error: compute %s\n", ggml_status_to_string(ec)); exit(1); }

    std::vector<float> out = t_get(packed);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void cmp_slice(const char * name, const std::vector<float> & a, const std::vector<float> & b,
        int64_t off, int64_t n) {
    double maxd = 0.0, sum = 0.0;
    int64_t imax = -1;
    for (int64_t i = 0; i < n; ++i) {
        const double dd = fabs((double) a[off+i] - (double) b[off+i]);
        if (dd > maxd) { maxd = dd; imax = i; }
        sum += dd;
    }
    double sa = 0.0, sb = 0.0;
    for (int64_t i = 0; i < n; ++i) { sa += fabs(a[off+i]); sb += fabs(b[off+i]); }
    printf("  %-6s n=%8lld  cpu_sumabs=%12.6g  vk_sumabs=%12.6g  max|d|=%.6g  mean|d|=%.6g",
           name, (long long) n, sa, sb, maxd, sum/n);
    if (imax >= 0) {
        printf("  at=%lld (cpu=%.6g vk=%.6g)", (long long) imax, a[off+imax], b[off+imax]);
    }
    printf("\n");
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b, int64_t off, int64_t n) {
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double dd = fabs((double) a[off+i] - (double) b[off+i]);
        if (dd > m) m = dd;
    }
    return m;
}

// build a T=Tt scratch layout out of the full-length one (alpha/vsum/delta/ddelta/states
// prefixes; the dS region is input garbage and only has to exist)
static std::vector<float> sub_scratch(const std::vector<float> & sc, const dims_t & d, int64_t Tt) {
    const int64_t S = d.S, H = d.H, B = d.B, S2 = S*S, HB = H*B;
    const int64_t aT = d.T*S*HB;
    std::vector<float> out;
    out.reserve((2*Tt + 2)*S2*HB + 4*Tt*S*HB);
    auto app = [&](int64_t src_off, int64_t n) {
        out.insert(out.end(), sc.begin() + src_off, sc.begin() + src_off + n);
    };
    app(0,             Tt*S*HB);              // alpha
    app(  aT,          Tt*S*HB);              // vsum
    app(2*aT,          Tt*S*HB);              // delta
    app(3*aT,          Tt*S*HB);              // ddelta
    app(4*aT,          S2*HB);                // dstate (garbage, overwritten)
    app(4*aT + S2*HB,  Tt*S2*HB);             // dS (input garbage, overwritten)
    app(4*aT + S2*HB + d.T*S2*HB, (Tt+1)*S2*HB); // states
    return out;
}

static std::vector<float> sub_grad(const std::vector<float> & gr, const dims_t & d, int64_t Tt) {
    const int64_t row = d.S*d.H;
    std::vector<float> out;
    out.reserve(row*(Tt*d.B + d.K*d.S*d.B));
    out.insert(out.end(), gr.begin(), gr.begin() + row*Tt*d.B);
    const int64_t snap_off = row*d.T*d.B;
    out.insert(out.end(), gr.begin() + snap_off, gr.begin() + snap_off + row*d.K*d.S*d.B);
    return out;
}


int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <dumpdir> [S Hq H T B K]\n", argv[0]);
        return 1;
    }
    const char * dir = argv[1];
    dims_t d;
    d.S  = argc > 2 ? atoll(argv[2]) : 128;
    d.Hq = argc > 3 ? atoll(argv[3]) : 16;
    d.H  = argc > 4 ? atoll(argv[4]) : 16;
    d.T  = argc > 5 ? atoll(argv[5]) : 256;
    d.B  = argc > 6 ? atoll(argv[6]) : 1;
    d.K  = argc > 7 ? atoll(argv[7]) : 1;
    printf("dims: S=%lld Hq=%lld H=%lld T=%lld B=%lld K=%lld\n",
           (long long) d.S, (long long) d.Hq, (long long) d.H, (long long) d.T, (long long) d.B, (long long) d.K);

    const std::vector<float> q       = load_f32(dir, "q");
    const std::vector<float> k       = load_f32(dir, "k");
    const std::vector<float> v       = load_f32(dir, "v");
    const std::vector<float> beta    = load_f32(dir, "beta");
    const std::vector<float> grad    = load_f32(dir, "grad");
    const std::vector<float> scratch = load_f32(dir, "scratch");
    printf("inputs: q=%zu k=%zu v=%zu beta=%zu grad=%zu scratch=%zu floats\n",
           q.size(), k.size(), v.size(), beta.size(), grad.size(), scratch.size());

    // recover v's token stride from the dumped span: size = row + (H-1)*nb1 + (T-1)*nb2
    const int64_t v_row = d.S*4;
    const int64_t v_nb1 = v_row;
    const int64_t v_nb2 = d.T > 1
        ? ((int64_t) v.size()*4 - v_row - (d.H-1)*v_nb1) / (d.T-1)
        : v_row*d.H;
    printf("v layout: row=%lld nb1=%lld nb2=%lld\n", (long long) v_row, (long long) v_nb1, (long long) v_nb2);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t vk  = ggml_backend_vk_init(0);
    if (!vk) { fprintf(stderr, "error: no vulkan backend\n"); return 1; }

    std::vector<int64_t> tts = { 1, 2, 3, 4, 8, 16, 64, d.T };
    for (size_t it = 0; it < tts.size(); ++it) {
        const int64_t Tt = tts[it];
        dims_t dt = d;
        dt.T = Tt;
        const std::vector<float> qs  = std::vector<float>(q.begin(), q.begin() + d.S*d.Hq*Tt*d.B);
        const std::vector<float> ks  = std::vector<float>(k.begin(), k.begin() + d.S*d.Hq*Tt*d.B);
        const std::vector<float> bs  = std::vector<float>(beta.begin(), beta.begin() + d.H*Tt*d.B);
        const std::vector<float> grs = sub_grad(grad, d, Tt);
        const std::vector<float> scs = sub_scratch(scratch, d, Tt);

        const std::vector<float> p_cpu = run_back(cpu, dt, qs, ks, bs, grs, scs, v, v_nb2);
        const std::vector<float> p_vk  = run_back(vk,  dt, qs, ks, bs, grs, scs, v, v_nb2);

        const int64_t nq = qs.size(), nk = ks.size();
        const int64_t nv = d.S*d.H*Tt*d.B, ng = d.H*Tt*d.B, nb = bs.size(), ns = d.S*d.S*d.H*d.B;
        const int64_t offs[6] = { 0, nq, nq+nk, nq+nk+nv, nq+nk+nv+ng, nq+nk+nv+ng+nb };
        const int64_t sizes[6] = { nq, nk, nv, ng, nb, ns };
        const char * names[6] = { "dq", "dk", "dv", "dg", "dbeta", "dstate" };

        if (Tt == d.T) {
            printf("\n== full T=%lld: per-slice detail ==\n", (long long) Tt);
            double sc = 0.0, sv = 0.0;
            for (float x : p_cpu) sc += fabsf(x);
            for (float x : p_vk)  sv += fabsf(x);
            printf("  total: cpu_sumabs=%.6g vk_sumabs=%.6g\n", sc, sv);
            for (int i = 0; i < 6; ++i) cmp_slice(names[i], p_cpu, p_vk, offs[i], sizes[i]);
        } else {
            printf("T=%4lld  max|d|:", (long long) Tt);
            for (int i = 0; i < 6; ++i) {
                printf(" %s=%.4g", names[i], max_abs_diff(p_cpu, p_vk, offs[i], sizes[i]));
            }
            printf("\n");
            if (Tt == 1) {
                // double-precision reference for dstate at t=0:
                // dS = scale*q(x)dO, dd = dS.k, dstate = alpha*(dS - beta*k*dd)
                const double scale = 1.0 / sqrt((double) d.S);
                const int64_t o_s = offs[5];
                for (int64_t hh = 0; hh < 2; ++hh) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < d.S; ++i) dot += q[hh*d.S + i] * k[hh*d.S + i];
                    for (int64_t jj = 0; jj < 2; ++jj) {
                        for (int64_t ii = 0; ii < 2; ++ii) {
                            const double dO = grad[hh*d.S + jj];
                            const double alpha = scratch[hh*d.S + ii]; // t=0
                            const double ex = scale * dO * alpha *
                                (q[hh*d.S + ii] - beta[hh] * k[hh*d.S + ii] * dot);
                            const int64_t idx = o_s + ii + d.S*jj + d.S*d.S*hh;
                            printf("  ref dstate[h=%lld,j=%lld,i=%lld]: cpu=%.7g vk=%.7g ref=%.7g\n",
                                   (long long) hh, (long long) jj, (long long) ii,
                                   p_cpu[idx], p_vk[idx], ex);
                        }
                    }
                }
            }
        }
    }

    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    return 0;
}
