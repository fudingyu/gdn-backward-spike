#!/bin/bash
# E4: exact (keep-alive) grad dump of the damage-relevant chains:
#  - blk.0's whole backward section (node range #10400-12600): produces the acc NaN seen by
#    the reliable OPT_GRAD probe at ~240.
#  - blk.23's attn-gated neighborhood (where the unreliable dump showed the first "NaN").
# Dumps iters [228,245] so the event is bracketed even if the layout perturbation shifts it.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start event-probe2 %Y-%m-%d %H:%M:%S"
KEEP="#10400-12600,grad for attn_gated-23,grad for node_4738,grad for node_4739,grad for attn_pregate-23,grad for gate_sigmoid-23,grad for kqv-23,grad for norm-23,grad for Qcur_reshaped-23"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_KEEP_GRAD_PATTERNS="$KEEP" \
GGML_DUMP_GRAD_PATTERNS="$KEEP,-0,blk.0." \
GGML_DUMP_GRAD_EVERY=1 \
GGML_DUMP_GRAD_MIN=228 \
GGML_DUMP_GRAD_MAX=245 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_event_probe3.gguf > run_event_probe3.log 2>&1 &
LP=$!
LAST=0
for i in $(seq 1 600); do
    sleep 2
    LAST=$(grep -oE "GRAD_DUMP iter=[0-9]+" run_event_probe3.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$LAST" ] && [ "$LAST" -ge 247 ] 2>/dev/null; then
        break
    fi
done
sleep 3
taskkill //F //PID $LP 2>/dev/null
echo "probe2 done: last iter=$LAST, dump lines=$(grep -c '^GRAD_DUMP' run_event_probe3.log)"
