#!/bin/bash
# E3: combined diagnostic at the NaN event window.
#  - OPT_NODE forward replay probe on the top-layer forward activations (reliable readbacks).
#  - keep-alive marking of the top-layer grad chain (GGML_KEEP_GRAD_PATTERNS) so the GRAD_DUMP
#    readbacks of those tensors are exact (no pool-reuse contamination).
#  - GRAD_DUMP ALL for iters [228,240]: kept tensors exact, others indicative.
# Self-terminates shortly after iter 240 (adapter not needed).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start event-probe %Y-%m-%d %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_OPT_PROBE_NODES="node_46,node_47,node_48" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=65536 \
GGML_KEEP_GRAD_PATTERNS="grad for node_46,grad for node_47,grad for node_48" \
GGML_DUMP_GRAD_PATTERNS="ALL" \
GGML_DUMP_GRAD_EVERY=1 \
GGML_DUMP_GRAD_MIN=228 \
GGML_DUMP_GRAD_MAX=240 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_event_probe.gguf > run_event_probe.log 2>&1 &
LP=$!
LAST=0
for i in $(seq 1 600); do
    sleep 2
    LAST=$(grep -oE "GRAD_DUMP iter=[0-9]+" run_event_probe.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$LAST" ] && [ "$LAST" -ge 242 ] 2>/dev/null; then
        break
    fi
done
sleep 3
taskkill //F //PID $LP 2>/dev/null
echo "event probe done: last iter=$LAST, dump lines=$(grep -c '^GRAD_DUMP' run_event_probe.log), node lines=$(grep -c '^OPT_NODE' run_event_probe.log)"
