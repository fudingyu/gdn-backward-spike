#!/bin/bash
# Real SFT corpus, 1 full epoch at lr=1e-5 with the recommended stability stack:
#   GGML_OPT_SANITIZE_GRAD=1     AdamW skips non-finite gradients
#   GGML_VK_FORCE_F32_ACC=1      f32 accumulation in the quantized matmul path
#   GGML_VK_OUT_PROD_F16=0       no f16 operands in OUT_PROD
# A light gradient probe every 20 steps reports whether a NaN appeared in layer 0's GDN alpha path.
# 3501 samples / 578,068 tokens -> ~4514 items -> about 2 h on the 780M.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_PROBE_NODES="blk.0.ssm_alpha.weight.lora_b" \
GGML_OPT_PROBE_EVERY=20 \
GGML_OPT_PROBE_ELEM=256 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_real_fixD.gguf > run_real_fixD.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms md5=$(md5sum out_real_fixD.gguf 2>/dev/null | cut -d' ' -f1)"
