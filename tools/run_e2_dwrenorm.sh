#!/bin/bash
# E2 (restart): the directional guard - GGML_OPT_DW_RENORM_MAX=1.6 pins each target's
# contracted gain |dW|_F (threshold = E1's healthy-start max 1.46 x 1.1). |dW|_F bounds every
# degree of freedom at once (element magnitudes, factor distribution, direction alignment) -
# E1 showed the elementwise caps leak via energy redistribution (anf +60% with amax pinned)
# and alignment growth (0.595 -> 0.780, turning up exactly at the loss turn).
# Kill protocol: by WINPID (ps -W), never by image name - sibling scripts' image-wide
# taskkills were the "silent deaths" of 11/22-23.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start e2-dwrenorm %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 \
GGML_OPT_A_RENORM_MAX=0.05 \
GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 \
GGML_OPT_DW_DUMP_EVERY=100 \
GGML_OPT_DW_DUMP_MIN=1000 \
GGML_OPT_DW_DUMP_MAX=2400 \
GGML_OPT_DW_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_e2_dwrenorm.gguf > run_e2_dwrenorm.log 2>&1 &
LPID=$!
WINPID=""
for i in $(seq 1 500); do
  sleep 30
  if ! kill -0 $LPID 2>/dev/null; then break; fi
  if [ -z "$WINPID" ]; then
    WINPID=$(ps -W 2>/dev/null | awk -v m=$LPID '$1==m && tolower($0) ~ /llama-finetune/ {print $4}' | head -1)
  fi
  if tr '\r' '\n' < run_e2_dwrenorm.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"e2 cap 2400 reached, killing WINPID=$WINPID"
    if [ -n "$WINPID" ]; then taskkill //F //PID "$WINPID" 2>/dev/null; else date +"no winpid found, leaving process"; fi
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   e2-dwrenorm %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "DW_RENORM" run_e2_dwrenorm.log
cat out_e2_dwrenorm.gguf.meta 2>/dev/null
