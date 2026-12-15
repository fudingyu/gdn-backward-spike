#!/bin/bash
# D8: the overnight deliverable run. 3 epochs over the full corpus, shuffled, both LoRA gain
# factors pinned (B<=0.014, A<=0.05, checked every 10 steps) so the gain never reaches the
# forward stability cliff that killed every unguarded run at ~1000-2000 steps, and
# GGML_FT_BEST_CKPT capturing the lowest-loss state continuously. Whatever happens late, the
# best file is the deliverable.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start shuffle-d8-overnight %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 \
GGML_OPT_A_RENORM_MAX=0.05 \
GGML_OPT_B_RENORM_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 3 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_shuffle_d8.gguf > run_shuffle_d8.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   shuffle-d8-overnight %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_shuffle_d8.gguf 2>/dev/null | cut -d' ' -f1)"
grep -a "best checkpoint saved" run_shuffle_d8.log | tail -3
cat out_shuffle_d8.gguf.meta 2>/dev/null
