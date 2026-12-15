#!/bin/bash
# A2: attribution control for A1 - m/v zero + bias-correction restart at step 600, but lr
# UNCHANGED (no GGML_OPT_MV_RESET_LR_SCALE). If A2 also resets the climb, the reset comes
# from the optimizer-state clearing, not the lr change.
# Capped at iteration 1300 (the attribution window is 600-1300); the killed run still
# delivers its minimum checkpoint via GGML_FT_BEST_CKPT.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start reset-a2 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_MV_RESET_AT=600 \
GGML_FT_BEST_CKPT=1 \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_reset_a2.gguf > run_reset_a2.log 2>&1 &
LPID=$!
for i in $(seq 1 400); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_reset_a2.log 2>/dev/null | grep -q "data=0001300/"; then
    date +"reset-a2 cap 1300 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   reset-a2 %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -a "MV_RESET\|best checkpoint saved" run_reset_a2.log | tail -4
cat out_reset_a2.gguf.meta 2>/dev/null
