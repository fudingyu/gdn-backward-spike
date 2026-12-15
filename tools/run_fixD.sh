#!/bin/bash
# Fix test D: sanitize guard + f32 accumulation + no f16 OUT_PROD. Tests whether removing the f16
# gradient overflows keeps the model in a healthy regime (the guard alone prevents the fatal NaN but
# the affected parameters can still freeze).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
echo "start $(date +%H:%M:%S)"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_PROBE_NODES="blk.0.ssm_alpha.weight.lora_b" \
GGML_OPT_PROBE_EVERY=1 \
GGML_OPT_PROBE_ELEM=256 \
GGML_OPT_PROBE_LOGITS=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8_tiny.txt -c 256 -b 256 -ub 256 \
  --epochs 4 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
  -o out_fixD.gguf > run_fixD.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
