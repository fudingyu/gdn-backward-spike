#!/bin/bash
# Fix test C: non-finite gradient guard in AdamW (opt-in via GGML_OPT_SANITIZE_GRAD, separate
# Vulkan pipeline so the default path stays bit-identical). Default f16acc/OUT_PROD stack, lr=1e-5,
# 4 epochs; the default configuration poisons the weights at ~226 optimizer steps.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_PROBE_NODES="blk.0.ssm_alpha.weight.lora_b" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=256 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 4 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
  -o out_fixC.gguf > run_fixC.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
