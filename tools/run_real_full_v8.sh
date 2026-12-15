#!/bin/bash
# Task 2f (v8): adamw-beta2 hypothesis. Full-corpus SFT, all params train, identical to v2
# except GGML_OPT_ADAMW_BETA2=0.95. The v2/v5 climbs both landed at ~1000-1100 iterations,
# which is the 1/(1-beta2) = 1000-iteration v second-moment memory timescale: during the
# gradient ramp the lagging v underestimates the current scale and m/sqrt(v) overshoots.
# Prediction: beta2=0.95 (20-iteration memory) tracks the ramp and eliminates the climb.
# Recipe: fix + G-100 + sanitize + beta2 0.95.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start real-full-v8 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_OPT_ADAMW_BETA2=0.95 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_real_full_v8.gguf > run_real_full_v8.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_real_full_v8.gguf 2>/dev/null | cut -d' ' -f1)"
