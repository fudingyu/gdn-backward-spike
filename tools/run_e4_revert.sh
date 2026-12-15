#!/bin/bash
# E4: the trust-region revert guard. Full guard stack (shuffle + B/A renorm + DW renorm) plus
# GGML_OPT_REVERT_TOL=0.08 / _PATIENCE=3 / _EVERY=10: a RAM snapshot of every trainable param
# is refreshed at each new best loss, and when the smoothed loss sits above best*1.08 for 3
# consecutive checks the snapshot is restored and the AdamW momenta zeroed. The loss can never
# ratchet up: degradation is reverted instead of persisted, and every direction experiment
# restarts from the best state. Prediction: bar stays <= ~0.81 through 2400 (D7's trough 0.756
# + tol), reverts fire around the old degradation onset (~1850+), and the sawtooth keeps
# probing fresh directions.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start e4-revert %Y-%m-%d %H:%M:%S"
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
GGML_OPT_REVERT_TOL=0.08 \
GGML_OPT_REVERT_PATIENCE=3 \
GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_e4_revert.gguf > run_e4_revert.log 2>&1 &
LPID=$!
WINPID=""
for i in $(seq 1 500); do
  sleep 30
  if ! kill -0 $LPID 2>/dev/null; then break; fi
  if [ -z "$WINPID" ]; then
    WINPID=$(ps -W 2>/dev/null | awk -v m=$LPID '$1==m && tolower($0) ~ /llama-finetune/ {print $4}' | head -1)
  fi
  if tr '\r' '\n' < run_e4_revert.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"e4 cap 2400 reached, killing WINPID=$WINPID"
    if [ -n "$WINPID" ]; then taskkill //F //PID "$WINPID" 2>/dev/null; else date +"no winpid found, leaving process"; fi
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   e4-revert %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "REVERT" run_e4_revert.log
grep -a "REVERT iter" run_e4_revert.log | tail -3
cat out_e4_revert.gguf.meta 2>/dev/null
