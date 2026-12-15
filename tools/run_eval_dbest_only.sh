#!/bin/bash
# Single eval: dbest (the unguarded shuffled run's trough adapter, iter ~702) on
# data_sft_w800_1600. Retry after the first attempt died silently at iter 470.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start eval-dbest-retry %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_FT_APPLY_LORA=out_shuffle_d.best.gguf \
$L -m qwen35-08b-f16.gguf -f data_sft_w800_1600.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.000000001 -t 8 -ngl 99 --lora-r 8 \
   -o out_eval_dbest.gguf > run_eval_dbest.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   eval-dbest-retry %Y-%m-%d %H:%M:%S"
echo "eval-dbest-retry rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
tr '\r' '\n' < run_eval_dbest.log | grep -a "loss=" | tail -1
