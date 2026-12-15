#!/bin/bash
# D7: dual-factor renorm guard test. Shuffle + full alpha 16 + B pinned at 0.014 AND A pinned
# at 0.05 (checked every 10 steps). D6 showed pinning only B fails: A keeps growing and the
# product alpha*b*a reaches the cliff again by ~iter 1600 (bar 0.783@1501 -> 1.36@2035).
# With both factors pinned, DeltaW <= 2*0.014*0.05 = 0.0014 ~ 60% of the observed critical
# ~0.0024. Predictions: no degradation through 2400; loss declines toward the D6 trough.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start shuffle-d7 %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 \
GGML_OPT_A_RENORM_MAX=0.05 \
GGML_OPT_B_RENORM_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_shuffle_d7.gguf > run_shuffle_d7.log 2>&1 &
LPID=$!
for i in $(seq 1 500); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_shuffle_d7.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"shuffle-d7 cap 2400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   shuffle-d7 %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "RENORM" run_shuffle_d7.log
cat out_shuffle_d7.gguf.meta 2>/dev/null
