#!/bin/bash
# E8: exact dump of the corrupted base-weight dx MUL_MAT output (tensor named node_11950 in the
# probe3 numbering). Kept alive so the readback is exact; its src0/src1 names are printed.
# Window widened to 228-240 since the extra keep shifts the layout.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
date +"start event-probe5 %Y-%m-%d %H:%M:%S"
KEEP="#10400-12600,*node_11950,*node_11951,*ffn_down.weight (transposed)"
GGML_OPT_SANITIZE_GRAD=1 \
GGML_VK_FORCE_F32_ACC=1 \
GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_FREEZE_PATTERNS="ssm,ffn" \
GGML_KEEP_GRAD_PATTERNS="$KEEP" \
GGML_DUMP_GRAD_PATTERNS="$KEEP,-0,blk.0." \
GGML_DUMP_GRAD_EVERY=1 \
GGML_DUMP_GRAD_MIN=228 \
GGML_DUMP_GRAD_MAX=240 \
$L -m qwen35-08b-f16.gguf -f data_tail20.txt -c 256 -b 256 -ub 256 \
   --epochs 1 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_event_probe5.gguf > run_event_probe5.log 2>&1 &
LP=$!
LAST=0
for i in $(seq 1 600); do
    sleep 2
    LAST=$(grep -oE "GRAD_DUMP iter=[0-9]+" run_event_probe5.log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    if [ -n "$LAST" ] && [ "$LAST" -ge 242 ] 2>/dev/null; then
        break
    fi
done
sleep 3
taskkill //F //PID $LP 2>/dev/null
echo "probe4 done: last iter=$LAST, dump lines=$(grep -c '^GRAD_DUMP' run_event_probe5.log)"
