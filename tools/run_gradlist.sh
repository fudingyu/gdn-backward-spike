#!/bin/bash
# E2 step 1: enumerate the grad-chain tensor names ("grad for ...") present in the gb_grad graph.
# Runs tail20 attnall for a few iterations, prints GRAD_LIST once, then gets killed (names only).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start gradlist %Y-%m-%d %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_DUMP_GRAD_PATTERNS="LIST" \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_gradlist.gguf > run_gradlist.log 2>&1 &
LP=$!
# wait until GRAD_LIST lines appear (they print on the first training-graph compute), then stop
for i in $(seq 1 90); do
    sleep 2
    if grep -q "^GRAD_LIST" run_gradlist.log 2>/dev/null; then
        sleep 2
        taskkill //F //PID $LP 2>/dev/null || kill $LP 2>/dev/null
        break
    fi
done
sleep 1
taskkill //F //PID $LP 2>/dev/null
echo "gradlist done: $(grep -c '^GRAD_LIST' run_gradlist.log 2>/dev/null) names"
