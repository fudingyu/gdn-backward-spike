#!/bin/bash
# C: periodic AdamW optimizer-state reset (the guard-design candidate). GGML_OPT_MV_RESET_EVERY
# fires the full reset (zero m/v + bias-correction restart) every N optimizer steps; the first
# one lands exactly at the true current-loss minimum (~iter 270), so this run doubles as the
# "reset at the true minimum" test and the periodic-guard sawtooth measurement.
# Config via env: C_EVERY (default 280), C_LR_SCALE (default 1.0 - pure state clearing at full
# lr; flip to 0.5 if A2/A3 show the lr change is the active ingredient).
# Capped at iteration 1400 (5 reset cycles); best-checkpoint delivers every trough.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
C_EVERY=${C_EVERY:-280}
C_LR_SCALE=${C_LR_SCALE:-1.0}
date +"start reset-c every=$C_EVERY lr_scale=$C_LR_SCALE %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_MV_RESET_EVERY=$C_EVERY \
GGML_OPT_MV_RESET_LR_SCALE=$C_LR_SCALE \
GGML_FT_BEST_CKPT=1 \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_reset_c.gguf > run_reset_c.log 2>&1 &
LPID=$!
for i in $(seq 1 400); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_reset_c.log 2>/dev/null | grep -q "data=0001400/"; then
    date +"reset-c cap 1400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   reset-c %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -a "MV_RESET\|best checkpoint saved" run_reset_c.log | tail -8
cat out_reset_c.gguf.meta 2>/dev/null
