#!/bin/bash
# D4: weight-evolution probe through the explosion window. Identical to D (shuffle, v2 recipe)
# plus GGML_DUMP_GRAD_PATTERNS="*step for": every 25th iteration between 700-1300 the AdamW step
# outputs (= the post-update adapter weights) are dumped with stats. Question: do the weights
# jump at the loss explosion (~950-1200 under shuffle) or drift smoothly into it?
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start shuffle-d5b %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_FT_BEST_CKPT=1 \
GGML_DUMP_GRAD_PATTERNS="*step for" \
GGML_DUMP_GRAD_EVERY=25 \
GGML_DUMP_GRAD_MIN=700 \
GGML_DUMP_GRAD_MAX=1300 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 --lora-alpha 8 \
   -o out_shuffle_d5b.gguf > run_shuffle_d5b.log 2>&1 &
LPID=$!
for i in $(seq 1 500); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_shuffle_d5b.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"shuffle-d5b cap 2400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   shuffle-d5b %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -a "GRAD_DUMP" run_shuffle_d5b.log | wc -l
cat out_shuffle_d5b.gguf.meta 2>/dev/null
