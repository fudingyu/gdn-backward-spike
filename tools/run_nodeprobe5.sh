#!/bin/bash
# Gradient/momentum probe: reads the gradient accumulator and AdamW m/v of every LoRA parameter
# after each training step. These live in persistent buffers outside the graph allocation pool, so a
# NaN there is trustworthy and identifies the module whose gradient overflowed at the poisoning step.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_OPT_PROBE_NODES="lora_a,lora_b" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=8192 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 4 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
  -o out_nodeprobe5.gguf > run_nodeprobe5.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
