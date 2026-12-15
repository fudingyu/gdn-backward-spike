#!/bin/bash
# D6: the B_RENORM guard test. Shuffle + full alpha 16 + GGML_OPT_B_RENORM_MAX=0.014
# (every lora_b parameter rescaled so max|b| <= 0.014, checked every 10 steps). D4 located
# the loss explosion at |b| ~ 0.021-0.023 (smooth growth ~1.9e-5/step crossing a forward
# stability cliff); the guard pins the gain below the cliff indefinitely.
# Predictions: (a) no explosion through 2400; (b) loss reaches the D-level trough (~0.67-0.72)
# and plateaus there. If (a)+(b) hold, multi-epoch training becomes stable and the deliverable
# run can go overnight.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start shuffle-d6 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 \
GGML_OPT_B_RENORM_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_shuffle_d6.gguf > run_shuffle_d6.log 2>&1 &
LPID=$!
for i in $(seq 1 500); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_shuffle_d6.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"shuffle-d6 cap 2400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   shuffle-d6 %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "B_RENORM" run_shuffle_d6.log
cat out_shuffle_d6.gguf.meta 2>/dev/null
