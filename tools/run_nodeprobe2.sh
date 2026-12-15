#!/bin/bash
# Per-node activation range probe, probe-step variant: one forward-only step per training step
# (GGML_OPT_PROBE_EVERY=1). The probe step does not update the optimizer; 4 epochs yield about
# 290 real optimizer steps, enough to reach the divergence seen at lr=1e-4.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_OPT_PROBE_NODES="l_out-,attn_norm-,ffn_out-,linear_attn_out-,attn_output-,final_output-,result_norm" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=65536 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 4 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 \
  -o out_nodeprobe2.gguf > run_nodeprobe2.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
