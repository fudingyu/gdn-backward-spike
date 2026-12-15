#!/bin/bash
# D: the decisive region-structure test. Identical to v2 (no reset, no freeze, fix+G-100+
# sanitize) but with GGML_OPT_SHUFFLE=1
GGML_OPT_LABEL_SMOOTH=0.1 - the first fully-shuffled run of this codebase.
# Every prior run walked the corpus in natural order (the dataset permutation starts as
# identity and the finetune path never shuffles), so the one-pass loss curve was region-local
# fitness and the ~iter 1000 explosion was a corpus region boundary.
# Prediction if the hypothesis holds: the current loss (now on truly random unseen windows)
# declines smoothly and stays low through the former event region (~950-1050) with no spike.
# Capped at 1400; best-checkpoint on.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start shuffle-d %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1
GGML_OPT_LABEL_SMOOTH=0.1 \
GGML_FT_BEST_CKPT=1
GGML_OPT_PROBE_LOGITS=1 \
GGML_OPT_PROBE_NODES="lora_b" \
GGML_OPT_PROBE_EVERY=50 \
GGML_OPT_PROBE_ELEM=64 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_shuffle_d3.gguf > run_shuffle_d3.log 2>&1 &
LPID=$!
for i in $(seq 1 400); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_shuffle_d3.log 2>/dev/null | grep -q "data=0001400/"; then
    date +"shuffle-d3 cap 1400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   shuffle-d %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -a "shuffled\|best checkpoint saved" run_shuffle_d3.log | tail -4
cat out_shuffle_d3.gguf.meta 2>/dev/null
