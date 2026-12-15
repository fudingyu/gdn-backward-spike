#!/bin/bash
# 5-episode A/B/A: serialized (default) vs GGML_VK_SERIALIZE_SUBMISSIONS=0
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
run() { # tag env...
  local tag=$1; shift
  local t0=$(date +%s%N)
  env "$@" $L -m qwen35-08b-f16.gguf -f toy_5x.txt -c 256 -b 256 -ub 256 \
    --epochs 5 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out_ab_$tag.gguf \
    > run_ab_$tag.log 2>&1
  local rc=$?; local t1=$(date +%s%N)
  local ms=$(( (t1-t0)/1000000 ))
  local md5=$(md5sum out_ab_$tag.gguf | cut -d' ' -f1)
  echo "RESULT $tag rc=$rc wall=${ms}ms md5=$md5 env=[$*]"
}
run serA
run asyncA GGML_VK_SERIALIZE_SUBMISSIONS=0
run serB
run asyncB GGML_VK_SERIALIZE_SUBMISSIONS=0
