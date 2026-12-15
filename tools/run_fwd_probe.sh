#!/bin/bash
# E5: forward-activation probe (reliable OPT_NODE replay readbacks) on blk.1's chunked
# delta-net tensors around the event window. Answers: are the forward values clean at the
# event iterations? (If yes and the backward grad chain births NaN, the corruption is in the
# backward's reads/computation.)
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start fwd-probe %Y-%m-%d %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_OPT_PROBE_NODES="dnet_add_ch_lhs-1,dnet_add_ch_attn_solved-1,dnet_add_ch_state-1,decay_mask-1,kq-1,attn-1,k_b-1,v_b-1,g_cs-1,g_last_exp_t-1,k_cumdecay-1" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=262144 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_fwd_probe.gguf > run_fwd_probe.log 2>&1 &
LP=$!
LAST=0
for i in $(seq 1 900); do
    sleep 2
    LAST=$(grep -oE "OPT_NODE iter=[0-9]+" run_fwd_probe.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$LAST" ] && [ "$LAST" -ge 250 ] 2>/dev/null; then
        break
    fi
done
sleep 3
taskkill //F //PID $LP 2>/dev/null
echo "fwd probe done: last iter=$LAST, node lines=$(grep -c '^OPT_NODE' run_fwd_probe.log)"
