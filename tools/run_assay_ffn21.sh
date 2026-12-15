#!/bin/bash
# Surgical damage assay on the tail20 slice (~1041 windows, lr=1e-5): train ONLY blk.21 ffn loras.
# Their gradient path (loss -> output -> ... -> ffn backward) never passes any GDN backward, so a
# healthy curve exonerates the optimizer and convicts the GDN backward's d(x) as the damage source.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start assay-ffn21 %Y-%m-%d %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 GGML_OPT_FREEZE_PATTERNS="blk.0.,blk.1.,blk.2.,blk.3.,blk.4.,blk.5.,blk.6.,blk.7.,blk.8.,blk.9.,blk.10.,blk.11.,blk.12.,blk.13.,blk.14.,blk.15.,blk.16.,blk.17.,blk.18.,blk.19.,blk.20.,ssm,attn" $L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256    --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8    -o out_assay_ffn21.gguf > run_assay_ffn21.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
