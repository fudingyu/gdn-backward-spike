// minimal repro: load model, ctx, one decode with 2-token batch, logits on last
#include "llama.h"
#include <cstdio>
#include <vector>
int main(int argc, char** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 256; cp.no_perf = false;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const char* text = "hi";
    int n = -llama_tokenize(vocab, text, 2, nullptr, 0, true, true);
    fprintf(stderr, "tokens: %d\n", n); fflush(stderr);
    if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 2; }
    std::vector<llama_token> toks(n);
    llama_tokenize(vocab, text, 2, toks.data(), n, true, true);
    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
        llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n - 1, true);
    fprintf(stderr, "before process\n"); fflush(stderr);
    int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    fprintf(stderr, "after process rc=%d\n", rc); fflush(stderr);
    float* lg = llama_get_logits_ith(ctx, n - 1);
    fprintf(stderr, "logits ptr=%p\n", (void*) lg);
    return 0;
}
