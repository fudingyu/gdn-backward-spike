#!/bin/bash
# Full-epoch stability run on the real SFT corpus at lr=1e-6 (the rate that does not diverge).
# 3501 samples / 578,068 tokens -> ndata = (578068-257)/128 = 4514 items -> ~1.5 h.
set -u
cd "$(dirname "$0")/.."
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.000001 -t 8 -ngl 99 --lora-r 8 \
   -o out_real_full_lr6.gguf > run_real_full_lr6.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_real_full_lr6.gguf 2>/dev/null | cut -d' ' -f1)"
