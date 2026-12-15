#!/bin/bash
# Refined probge: intra-layer-0 activations + LoRA leaf tensors, after-compute forward replay.
# Goal: at the step where the optimizer poisons the weights, find the first NaN node and which
# LoRA adapter tensor went NaN.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_OPT_PROBE_NODES="l_out-0,l_out-1,attn_norm-0,attn_norm-1,result_norm,q_conv-0,k_conv-0,v_conv-0,conv_output_silu-0,beta-0,a_softplus-0,state_predelta-0,final_output-0,linear_attn_out-0,ffn_out-0,ffn_swiglu-0,lora_a,lora_b" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=8192 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 4 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
  -o out_nodeprobe4.gguf > run_nodeprobe4.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
