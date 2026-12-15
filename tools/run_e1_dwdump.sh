#!/bin/bash
# E1: delta-W diagnostic through the D7 degradation window. D7 recipe (shuffle + B<=0.014 +
# A<=0.05) plus GGML_OPT_DW_DUMP_EVERY=25 between iters 1000-2200: per-target dW Frobenius
# norm, factor norms and the alignment factor dwf/(bnf*anf). Question: does the contracted
# gain (or its alignment) keep growing while both factor norms are pinned - the directional
# drift that the scalar guards cannot see?
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start e1-dwdump %Y-%m-%d %H:%M:%S"
t0=$(date +%s%N)
GGML_OPT_SANITIZE_GRAD=1 \
GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 \
GGML_OPT_A_RENORM_MAX=0.05 \
GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_DUMP_EVERY=25 \
GGML_OPT_DW_DUMP_MIN=1000 \
GGML_OPT_DW_DUMP_MAX=2200 \
GGML_OPT_DW_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f data_sft_v8.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_e1_dwdump.gguf > run_e1_dwdump.log 2>&1 &
LPID=$!
for i in $(seq 1 500); do
  sleep 30
  kill -0 $LPID 2>/dev/null || break
  if tr '\r' '\n' < run_e1_dwdump.log 2>/dev/null | grep -q "data=0002400/"; then
    date +"e1 cap 2400 reached, killing"
    taskkill //F //IM llama-finetune.exe 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s%N)
date +"end   e1-dwdump %Y-%m-%d %H:%M:%S"
echo "rc=$rc wall=$(( (t1-t0)/1000000 ))ms"
grep -ac "DW_DUMP" run_e1_dwdump.log
cat out_e1_dwdump.gguf.meta 2>/dev/null
