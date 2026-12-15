#!/bin/bash
# Task 2e (v7): targeted-freeze hypothesis. Full-corpus SFT with ONLY the GDN blocks' attention
# adapters frozen (attn_qkv + attn_gate substrings match exactly the GDN blocks' qkv/gate loras;
# the full-attention blocks use attn_q/k/v/output and still train) + ssm + all ffn train.
# Rationale: the pre-fix assay matrix showed ffn-only training never climbs, while every config
# that trains the GDN blocks' attn path eventually destabilizes - their drift changes the scan's
# q/k directly. Recipe: fix + G-100 + sanitize.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start real-full-v9 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,attn_qkv,attn_gate" \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_real_full_v7.gguf > run_real_full_v9.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_real_full_v7.gguf 2>/dev/null | cut -d' ' -f1)"
