#!/bin/bash
# Re-test the frozen-transpose cache under the NEW async-submission default.
# 5 ep toy_5x, A/B/A: off, on, off, on (warm, same chain).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
run() {
  local tag=$1; shift
  local t0=$(date +%s%N)
  env "$@" $L -m qwen35-08b-f16.gguf -f toy_5x.txt -c 256 -b 256 -ub 256 \
    --epochs 5 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out_c2_$tag.gguf \
    > run_c2_$tag.log 2>&1
  local rc=$?
  local ms=$(( ($(date +%s%N)-t0)/1000000 ))
  echo "RESULT $tag rc=$rc wall=${ms}ms md5=$(md5sum out_c2_$tag.gguf | cut -d' ' -f1) env=[$*]"
}
run offA
run onA GGML_CACHE_FROZEN_TRANSPOSES=1
run offB
run onB GGML_CACHE_FROZEN_TRANSPOSES=1
