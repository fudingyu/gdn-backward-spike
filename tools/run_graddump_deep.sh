#!/bin/bash
# E2b: deep dump around the first NaN event (iter 232 in the deterministic rerun).
# Includes unnamed "grad for node_N" tensors in a node-index window that covers the ffn_down
# backward of blk.0 and its inputs, plus all -0 / blk.0. named grads. src0=[op|name] traces inputs.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start graddump-deep %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_DUMP_GRAD_PATTERNS="${PATTERNS:--0,blk.0.,node_}" \
GGML_DUMP_GRAD_EVERY=1 \
GGML_DUMP_GRAD_MIN=${MIN:-225} \
GGML_DUMP_GRAD_MAX=${MAX:-236} \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_graddump_deep.gguf > run_graddump_deep.log 2>&1 &
LP=$!
# stop once MAX+3 iterations are past (dump data complete in the log; adapter not needed)
for i in $(seq 1 600); do
    sleep 2
    LAST=$(grep -oE "GRAD_DUMP iter=[0-9]+" run_graddump_deep.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$LAST" ] && [ "$LAST" -ge $((MAX + 3)) ] 2>/dev/null; then
        break
    fi
done
sleep 3
taskkill //F //PID $LP 2>/dev/null
echo "deep dump done: $(grep -c '^GRAD_DUMP' run_graddump_deep.log) lines, last iter=$LAST"
