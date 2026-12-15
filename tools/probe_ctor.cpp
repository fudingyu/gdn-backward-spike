// minimal: only model load + context create, then print CTOR_OK and exit
#include "llama.h"
#include <cstdio>
int main(int argc, char** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    fprintf(stderr, "MODEL_OK\n"); fflush(stderr);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.no_perf = false;
    llama_context* ctx = llama_init_from_model(model, cp);
    fprintf(stderr, "CTX_OK ptr=%p\n", (void*) ctx); fflush(stderr);
    return 0;
}
