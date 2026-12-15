#!/bin/bash
# S3b: the hard form of the format-vs-content test, on the TRAINING side.
# Train 1 epoch on train80 with permuted answers (prompts untouched, format untouched).
# If the achieved loss matches the real-answer 1-epoch loss (from S4 epoch 1), then the
# objective CANNOT distinguish right from wrong - not an evaluation artefact but a property
# of the training signal itself. Same recipe, same schedule, only the answer content differs.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210

date +"start s3b-shuf-train %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_B_LR_SCALE=0.25 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f $D/train80_shuf.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_n1210_shuf1.gguf > $D/train80_shuf.log 2>&1
rc=$?
date +"end   s3b-shuf-train %H:%M:%S rc=$rc"
echo "shuf-1ep final: $(tr '\r' '\n' < $D/train80_shuf.log | grep -a 'loss=' | tail -1)"
cat out_n1210_shuf1.best.gguf.meta 2>/dev/null
