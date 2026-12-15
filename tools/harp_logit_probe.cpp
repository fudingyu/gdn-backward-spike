// HARP 四动作概率探针 —— 用本 fork 的 Vulkan 栈直接算 T1 协议需要的
// 模型动作概率（U/D/L/R），验证"协议评测链"可以在 GPU+Vulkan 上跑。
//
// 对应 harpll/t1_value.py::model_action_probs：
//   p = softmax over {ids of "U","D","L","R"} of logits at last position.
// 本工具对固定 prompt 输出四个动作的 logits 与 softmax 概率，并计时。
//
// 用法: harp_logit_probe <model.gguf> [prompt] [n_steps]
// 每步把上一步采样(贪心)拼进 prompt，模拟协议的逐步前向；打印每步 4 动作概率。
#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [prompt] [n_steps]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    std::string prompt = argc > 2 ? argv[2] :
        "机器人在 6×9 网格的位置 (0,0)，要去 (1,3)。障碍格：(0,3)、(1,2)、(3,3)。"
        "每步可 上(U)/下(D)/左(L)/右(R) 移动一格，不能出界或进障碍格。"
        "请给出最短移动序列（如 RRDLLU）。\n步骤:\n第1步: ";
    const int n_steps = argc > 3 ? atoi(argv[3]) : 8;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd_logit = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 1024;
    cp.n_ubatch = 1024;
    cp.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }

    // tokenize prompt
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(),
                                        nullptr, 0, true, true);
    std::vector<llama_token> tokens(n_prompt);
    llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(),
                   tokens.data(), n_prompt, true, true);

    // 动作 token：用 llama_tokenize 对单字符取 id（Qwen BPE 下 "U" 等为单 token）
    auto single = [&](const char * s) -> llama_token {
        llama_token t = -1;
        int r = llama_tokenize(vocab, s, 1, &t, 1, false, false);
        if (r < 0) { char buf2[8]; llama_token t2[4]; int r2 = llama_tokenize(vocab, s, 1, t2, 4, false, false); if (r2 > 0) t = t2[0]; }
        return t;
    };
    llama_token aU = single("U"), aD = single("D"), aL = single("L"), aR = single("R");
    printf("action token ids: U=%d D=%d L=%d R=%d (n_vocab=%d)\n",
           aU, aD, aL, aR, n_embd_logit);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<llama_token> seq = tokens;
    double total_ms = 0;
    for (int step = 0; step < n_steps; ++step) {
        llama_batch_ext_clear(batch);
        const int start = (step == 0) ? 0 : (int) seq.size() - 1; // step0: full prompt; then 1 new token
        for (int i = start; i < (int) seq.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, seq[i]);
            llama_pos pos = i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (i == (int) seq.size() - 1) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "process failed\n"); return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += ms;
        const float * logits = llama_get_logits_ith(ctx, (int) seq.size() - 1 - start);
        if (!logits) { fprintf(stderr, "no logits\n"); return 1; }
        double l[4] = { logits[aU], logits[aD], logits[aL], logits[aR] };
        double mx = l[0]; for (int i = 1; i < 4; ++i) mx = mx > l[i] ? mx : l[i];
        double e[4], s = 0;
        for (int i = 0; i < 4; ++i) { e[i] = exp(l[i] - mx); s += e[i]; }
        printf("step %2d (%6.1f ms, seq=%3d tok): U %.4f  D %.4f  L %.4f  R %.4f\n",
               step, ms, (int) seq.size(), e[0]/s, e[1]/s, e[2]/s, e[3]/s);
        // 贪心续一个动作 token（模拟协议逐面前向；真实协议由模型概率排名决定）
        int am = 0; for (int i = 1; i < 4; ++i) if (e[i] > e[am]) am = i;
        seq.push_back((const llama_token[]){aU,aD,aL,aR}[am]);
        // NOTE: 为保持 KV 一致性，真实协议应带 KV cache 增量前向；此处每步全量重算
        // （与 t1_value.py 的 model_action_probs 行为一致——它也是全量重算）。
    }
    printf("avg forward: %.1f ms/step (full recompute, seq up to %d tok)\n",
           total_ms / n_steps, (int) seq.size());
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
