#!/bin/bash
# E1: mechanism/fix test. Same attnall+probe config as run_probe_attn.sh but with
# GRAD_ABS_LIMIT=100 (per-element |g|>100 -> 0 at the optimizer step; the acc still holds raw
# values so the probe still shows the ramp/inf, but the weights never receive them).
# Success criterion: loss keeps descending past 0.85@660 (no climb) -> confirms the damage path
# is "huge finite grads applied by AdamW" and gives a working recipe for the full rerun.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start probe-attn-g100 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_OPT_PROBE_NODES="attn" \
GGML_OPT_PROBE_EVERY=20 \
GGML_OPT_PROBE_ELEM=65536 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_probe_attn_g100.gguf > run_probe_attn_g100.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_probe_attn_g100.gguf 2>/dev/null | cut -d' ' -f1)"
