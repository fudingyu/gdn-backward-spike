#!/bin/bash
# E3: per-tensor learning rate (GGML_OPT_B_LR_SCALE=0.25) on top of the full guard stack
# (shuffle + B/A renorm + DW renorm). The B factors' growth (~1.9e-5/step at lr 1e-5) is the
# fastest-moving degree of freedom; slowing it 4x should stretch the healthy window further
# (prediction: few or no DW renorms fire before iter 2400, and the loss declines slower than
# E2 because the adapter magnitude grows slower).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start e3-bscale %Y-%m-%d %H:%M:%S"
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
GGML_OPT_B_LR_SCALE=0.25 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_e3_bscale.gguf > run_e3_bscale.log 2>&1 &
LPID=$!
WINPID=""
for i in $(seq 1 500); do
  sleep 30
  if ! kill -0 $LPID 2>/dev/null; then break; fi
  if [ -z "$WINPID" ]; then
    WINPID=$(ps -W 2>/dev/null | awk -v m=$LPID '$1==m && tolower($0) ~ /llama-finetune/ {print $4}' | head -1)
  fi
  if tr '\r' '\n' < run_e3_bscale.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"e3 cap 2400 reached, killing WINPID=$WINPID"
    if [ -n "$WINPID" ]; then taskkill //F //PID "$WINPID" 2>/dev/null; else date +"no winpid found, leaving process"; fi
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   e3-bscale %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "DW_RENORM" run_e3_bscale.log
cat out_e3_bscale.gguf.meta 2>/dev/null
