#!/bin/bash
# Adapter evaluation via GGML_FT_APPLY_LORA + near-zero lr: the progress-bar loss is then the
# applied adapter's loss on the eval slice (data_sft_w800_1600.txt, held out from
# head700 which trained on windows <= 700). Validates whether the true current-loss minimum
# at iter ~270 (a1.best, ema 0.469) is real model quality or a data-difficulty artifact.
# REQUIRES the rebuilt exe (GGML_FT_APPLY_LORA).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe

run_eval () {
  local name="$1" adapter="$2"
  date +"start eval-$name %Y-%m-%d %H:%M:%S"
  t0=$(date +%s%N)
  GGML_OPT_SANITIZE_GRAD=1 \
  GGML_OPT_GRAD_ABS_LIMIT=100 \
  GGML_VK_FORCE_F32_ACC=1 \
  GGML_VK_OUT_PROD_F16=0 \
  GGML_FT_APPLY_LORA="$adapter" \
  $L -m qwen35-08b-f16.gguf -f data_sft_w800_1600.txt -c 256 -b 256 -ub 256 \
     --epochs 1 --val-split 0 -lr 0.000000001 -t 8 -ngl 99 --lora-r 8 \
     -o out_eval_${name}.gguf > run_eval_${name}.log 2>&1
  local rc=$?
  t1=$(date +%s%N)
  date +"end   eval-$name %Y-%m-%d %H:%M:%S"
  echo "eval-$name rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
  tr '\r' '\n' < run_eval_${name}.log | grep -a "loss=" | tail -1
}

run_eval a1best out_reset_a1.best.gguf
run_eval head700 out_real_head700.gguf
date +"EVALS DONE"
