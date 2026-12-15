#!/bin/bash
# Smoke test for the two new features: GGML_OPT_MV_RESET_* (mid-run AdamW optimizer-state
# reset, fires at step 40 here) and GGML_FT_BEST_CKPT (best-checkpoint auto-save).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
rm -f out_smoke.gguf out_smoke.best.gguf out_smoke.best.gguf.meta
date +"start smoke %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_MV_RESET_AT=40 \
GGML_OPT_MV_RESET_LR_SCALE=0.5 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_smoke.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_smoke.gguf > run_smoke_features.log 2>&1
rc=$?
t1=$(date +%s%N)
date +"end   %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
echo "=== MV_RESET lines ==="
grep -a "MV_RESET" run_smoke_features.log
echo "=== best-ckpt lines ==="
grep -a "best checkpoint\|best-checkpoint" run_smoke_features.log
echo "=== files ==="
ls -la out_smoke.gguf out_smoke.best.gguf out_smoke.best.gguf.meta 2>/dev/null
echo "=== meta ==="
cat out_smoke.best.gguf.meta 2>/dev/null
