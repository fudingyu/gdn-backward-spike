#!/bin/bash
# v12: clamp-vs-zero guard test on tail20 attnall with the coopmat1 fix.
# Same as run_probe_attn.sh (unguarded baseline: min 1.123@658, final 1.344@1041, zero NaN)
# plus G-100 with GGML_OPT_GRAD_ABS_CLAMP=1: oversized gradient elements are clamped to +-100
# instead of zeroed, preserving the update direction and avoiding the AdamW m/v decay distortion
# of the zero mode. Prediction: the late climb (+20%) reduces or vanishes.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start probe-attn-clamp %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_OPT_GRAD_ABS_CLAMP=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_OPT_PROBE_NODES="attn" \
GGML_OPT_PROBE_EVERY=20 \
GGML_OPT_PROBE_ELEM=65536 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_probe_attn_clamp.gguf > run_probe_attn_clamp.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_probe_attn_clamp.gguf 2>/dev/null | cut -d' ' -f1)"
