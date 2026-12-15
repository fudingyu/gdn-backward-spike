#!/bin/bash
# A1: v2 replica (full corpus 5033 windows, all adapter families, fix + G-100 + sanitize)
# + AdamW optimizer-state reset after step 600 (v2 minimum: 0.7166@527, climb starts ~600)
# + lr halved from the first post-reset step on (the user-prescribed guard: m/v zero + lr/2).
# GGML_FT_BEST_CKPT=1 auto-captures the minimum-loss state. Full pass, no cap: if the climb
# resets, the tail measures how far fresh-state training can go; if not, the curve documents
# the climb shape and the best file still delivers the minimum.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start reset-a1 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_MV_RESET_AT=600 \
GGML_OPT_MV_RESET_LR_SCALE=0.5 \
GGML_FT_BEST_CKPT=1 \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_reset_a1.gguf > run_reset_a1.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   reset-a1 %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_reset_a1.gguf 2>/dev/null | cut -d' ' -f1)"
grep -a "MV_RESET\|best checkpoint saved" run_reset_a1.log | tail -5
cat out_reset_a1.gguf.meta 2>/dev/null
