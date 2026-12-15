#!/bin/bash
# E5: the corrected trust-region revert guard. Same as E4 but the snapshot anchor is the EMA
# minimum instead of the raw minimum (E4's raw anchor captured single-window lucky minima and
# then reverted forever - 45 reverts, best stuck at one window's value). With the EMA anchor
# the restored state is a state whose TYPICAL loss was the best seen, so the guard only fires
# on genuine sustained degradation. tol=0.10, patience=3.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start e5-revert-ema %Y-%m-%d %H:%M:%S"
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
GGML_OPT_DW_EVERY=10 \
GGML_OPT_REVERT_TOL=0.10 \
GGML_OPT_REVERT_PATIENCE=3 \
GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_e5_revert_ema.gguf > run_e5_revert_ema.log 2>&1 &
LPID=$!
WINPID=""
for i in $(seq 1 500); do
  sleep 30
  if ! kill -0 $LPID 2>/dev/null; then break; fi
  if [ -z "$WINPID" ]; then
    WINPID=$(ps -W 2>/dev/null | awk -v m=$LPID '$1==m && tolower($0) ~ /llama-finetune/ {print $4}' | head -1)
  fi
  if tr '\r' '\n' < run_e5_revert_ema.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"e5 cap 2400 reached, killing WINPID=$WINPID"
    if [ -n "$WINPID" ]; then taskkill //F //PID "$WINPID" 2>/dev/null; else date +"no winpid found, leaving process"; fi
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   e5-revert-ema %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -a "REVERT iter" run_e5_revert_ema.log | tail -3
grep -ac "REVERT iter" run_e5_revert_ema.log
cat out_e5_revert_ema.gguf.meta 2>/dev/null
