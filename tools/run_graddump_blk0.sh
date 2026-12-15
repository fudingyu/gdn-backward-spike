#!/bin/bash
# E2 step 2: dump blk.0's gradient chain op-by-op around its inf event (iters 221-240, margin
# 200-250). GRAD_DUMP lines show the first non-finite element index + context for every grad
# tensor matching the patterns, in graph order -> the first tensor that goes bad pins the op.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start graddump %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_DUMP_GRAD_PATTERNS="${PATTERNS:--0,blk.0.}" \
GGML_DUMP_GRAD_EVERY=1 \
GGML_DUMP_GRAD_MAX=250 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_graddump.gguf > run_graddump.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
