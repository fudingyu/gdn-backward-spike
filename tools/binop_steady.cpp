// Steady-state bandwidth of the elementwise training-graph shapes on Vulkan.
//
// The elementwise ops in the training graph run at 33-55 GB/s while a contiguous f32
// copy reaches 57 GB/s. This tool answers whether that gap is kernel headroom or simply
// the cost of extra streams: it times, for each shape, a pure cpy (2 streams) and add /
// mul / scale (3 streams) on the same backend with the same shapes as the graph.
//
// Usage: binop_steady [vk] [iterations]
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct shp { const char * name; int64_t n0, n1, n2, n3; };

static const shp shapes[] = {
    { "6144x256 ", 6144, 256, 1, 1 },
    { "3584x256 ", 3584, 256, 1, 1 },
    { "1024x256 ", 1024, 256, 1, 1 },
    { "128x64x4x16", 128, 64, 4, 16 },
    { "64x128x4x16", 64, 128, 4, 16 },
    { "128x16x256", 128, 16, 256, 1 },
    { "4096x1024x4", 4096, 1024, 4, 1 },
    { "4096x4096x4", 4096, 4096, 4, 1 },
};

static double time_graph(ggml_backend_t backend, ggml_cgraph * gf, int iters, int warmup) {
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / iters;
}

int main(int argc, char ** argv) {
    const int iters = argc > 2 ? atoi(argv[2]) : 30;

    ggml_backend_t backend = ggml_backend_vk_init(0);
    if (!backend) {
        printf("vulkan backend init failed\n");
        return 1;
    }
    const size_t bytes_per_graph = 512u*1024u*1024u;

    printf("%-14s %10s %10s %10s %10s %10s\n",
           "shape", "cpy ms", "add ms", "mul ms", "scale ms", "add GB/s");
    for (const auto & s : shapes) {
        const int64_t ne = s.n0*s.n1*s.n2*s.n3;
        const double mb = (double) ne * 4.0 / (1024.0*1024.0);

        double res[4] = {0,0,0,0};
        for (int kind = 0; kind < 4; ++kind) {
            ggml_init_params ip = { bytes_per_graph, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.n0, s.n1, s.n2, s.n3);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.n0, s.n1, s.n2, s.n3);
            ggml_tensor * out = nullptr;
            switch (kind) {
                case 0: out = ggml_cpy(ctx, a, ggml_dup_tensor(ctx, a)); break;
                case 1: out = ggml_add(ctx, a, b); break;
                case 2: out = ggml_mul(ctx, a, b); break;
                case 3: out = ggml_scale(ctx, a, 2.0f); break;
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) { printf("%s: alloc failed\n", s.name); ggml_free(ctx); return 1; }
            std::vector<float> h((size_t) ne, 1.0f);
            ggml_backend_tensor_set(a, h.data(), 0, h.size()*sizeof(float));
            ggml_backend_tensor_set(b, h.data(), 0, h.size()*sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            res[kind] = time_graph(backend, gf, iters, 5);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // f16 variants: the same shapes at half the bytes. If these are dispatch-bound rather
        // than bandwidth-bound they will not scale, which decides whether an f16 activation
        // dtype could pay for itself.
        double res16[2] = {0,0};
        for (int kind = 0; kind < 2; ++kind) {
            ggml_init_params ip = { bytes_per_graph, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n0, s.n1, s.n2, s.n3);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n0, s.n1, s.n2, s.n3);
            ggml_tensor * out = (kind == 0) ? ggml_add(ctx, a, b) : ggml_mul(ctx, a, b);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) { printf("%s: alloc failed (f16)\n", s.name); ggml_free(ctx); return 1; }
            std::vector<ggml_fp16_t> h((size_t) ne, ggml_fp32_to_fp16(1.0f));
            ggml_backend_tensor_set(a, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(b, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            res16[kind] = time_graph(backend, gf, iters, 5);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // add touches a, b and the output: 3 x mb
        const double add_gbs = 3.0*mb/(res[1]/1000.0)/1024.0;
        printf("%-14s %10.3f %10.3f %10.3f %10.3f %10.1f   f16: add %7.3f mul %8.3f (x%.2f)\n",
               s.name, res[0], res[1], res[2], res[3], add_gbs,
               res16[0], res16[1], res[1]/res16[0]);
    }
    ggml_backend_free(backend);
    return 0;
}
