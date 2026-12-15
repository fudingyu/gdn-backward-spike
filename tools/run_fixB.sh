#!/bin/bash
# Fix test B: disable the f16 OUT_PROD path AND force f32 accumulation for the quantized mul_mat
# path. Goal: check whether removing all f16 gradient accumulations prevents the poisoning of the
# LoRA weights. lr=1e-5, 8 epochs = ~1160 optimizer steps (default poisons at ~226, f32acc alone at
# ~540).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_VK_OUT_PROD_F16=0 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_OPT_PROBE_NODES="lora_a,lora_b" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=4096 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 8 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
  -o out_fixB.gguf > run_fixB.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
