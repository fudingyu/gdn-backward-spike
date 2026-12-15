#!/bin/bash
# REPLACED IN FLIGHT (21:1x): G-100 was superseded by the freeze-ssm decisive experiment, since
# G-1000 already showed the magnitude guard cannot stop the climb. This script rebuilds
# llama-finetune (picking up GGML_OPT_FREEZE_PATTERNS) and runs the freeze experiment.
# The original G-100 script is kept as tools/run_real_g100.sh.keep.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
echo "rebuild llama-finetune (FREEZE_PATTERNS support) $(date +%H:%M:%S)"
ninja -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk llama-finetune || { echo "BUILD FAILED"; exit 1; }
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start freeze-ssm %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm" \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_real_freezessm.gguf > run_real_freezessm.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_real_freezessm.gguf 2>/dev/null | cut -d' ' -f1)"
