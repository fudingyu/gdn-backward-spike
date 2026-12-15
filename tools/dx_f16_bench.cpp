// Does the dx tok_embd GEMM (k=248320, m=1024, n=256) get faster with an f16 B operand?
//
// In the training graph this node is
//   A = cont(transpose(token_embd.weight)) f16 [248320, 1024]   508 MB, read only by this node
//   B = grad of the cross-entropy input      f32 [248320, 256]  254 MB, read only by this node
//   D = f32 [1024, 256]
// and it costs ~185-206 ms in-graph (75 ms standalone). The B operand is 1/3 of the traffic and,
// because the output has 16 m-tiles, it is re-read once per m-tile.
//
// This bench times the same shape with B f32 and B f16 under the two accumulator settings, so the
// decision to change the CE-backward output dtype is made on measured data.
//
// Usage: dx_f16_bench [iters]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double run_case(ggml_backend_t backend, ggml_type btype, bool acc_f32, int iters, int warmup,
                       double * checksum) {
    ggml_init_params ip = { 1024u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t k = 248320, m = 1024, n = 256;

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, btype, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    if (acc_f32) {
        ggml_prec_set_acc(out, GGML_PREC_F32);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        printf("  alloc failed (b=%s acc=%s)\n", ggml_type_name(btype), acc_f32 ? "f32" : "f16");
        ggml_free(ctx);
        return -1;
    }

    const size_t na = (size_t) k * m;
    std::vector<ggml_fp16_t> ha(na);
    for (size_t i = 0; i < na; ++i) {
        ha[i] = ggml_fp32_to_fp16(0.05f + 0.15f*sinf(0.013f*(float)i));
    }
    ggml_backend_tensor_set(a, ha.data(), 0, na*sizeof(ggml_fp16_t));

    const size_t nb = (size_t) k * n;
    if (btype == GGML_TYPE_F32) {
        std::vector<float> hb(nb);
        for (size_t i = 0; i < nb; ++i) {
            hb[i] = 0.1f + 0.9f*sinf(0.017f*(float)i);
        }
        ggml_backend_tensor_set(b, hb.data(), 0, nb*sizeof(float));
    } else {
        std::vector<ggml_fp16_t> hb(nb);
        for (size_t i = 0; i < nb; ++i) {
            hb[i] = ggml_fp32_to_fp16(0.1f + 0.9f*sinf(0.017f*(float)i));
        }
        ggml_backend_tensor_set(b, hb.data(), 0, nb*sizeof(ggml_fp16_t));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);

    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()/iters;

    std::vector<float> ho((size_t) m * n);
    ggml_backend_tensor_get(out, ho.data(), 0, ho.size()*sizeof(float));
    double s = 0.0;
    for (size_t i = 0; i < ho.size(); ++i) {
        s += (double) ho[i];
    }
    *checksum = s;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 20;

    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) {
        printf("vulkan init failed\n");
        return 1;
    }

    const double moved_f32 = (508.0 + 254.0 + 1.0) * 1024.0*1024.0; // A + B + D bytes
    const double moved_f16 = (508.0 + 127.0 + 1.0) * 1024.0*1024.0;

    printf("%-22s %10s %10s %10s\n", "config", "ms", "eff GB/s", "checksum");
    struct { ggml_type b; bool acc; const char * name; double bytes; } cases[] = {
        { GGML_TYPE_F32, true,  "B=f32 acc=f32 (now)", moved_f32 },
        { GGML_TYPE_F16, true,  "B=f16 acc=f32",       moved_f16 },
        { GGML_TYPE_F16, false, "B=f16 acc=f16",       moved_f16 },
    };
    for (auto & c : cases) {
        double ck = 0;
        const double ms = run_case(backend, c.b, c.acc, iters, 5, &ck);
        if (ms > 0) {
            printf("%-22s %10.2f %10.1f %14.4f\n", c.name, ms, c.bytes/(ms/1000.0)/1e9, ck);
        }
    }
    ggml_backend_free(backend);
    return 0;
}
