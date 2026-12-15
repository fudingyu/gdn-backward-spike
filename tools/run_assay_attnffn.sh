#!/bin/bash
# Assay 2: train attn+ffn loras, freeze ssm only (same config as the climbing freeze-ssm run) on tail20. Every layer k<21 ffn grad
# passes through the GDN backwards of layers above it (d(y_k) produced there). A climb here, with
# the ffn21-only assay clean, convicts the GDN backward d(x) as the contamination channel.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start assay-attnffn %Y-%m-%d %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm" \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_assay_attnffn.gguf > run_assay_attnffn.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
