#!/bin/bash
# S4: honest retrain on the record-disjoint split, 3 epochs, final recipe.
# The previous deliverable was trained on data_sft_v8.txt while its "held-out" eval slice was
# a byte substring of that same file, so its 0.50650 was in-sample loss. This trains on
# train80.txt (2800 records) and is scored on holdout20.txt (701 records, zero prompt overlap).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
OUTG=out_n1210_train80.gguf

date +"start s4-train80 %Y-%m-%d %H:%M:%S"
t0=$(date +%s)

GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_B_LR_SCALE=0.25 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f $D/train80.txt -c 256 -b 256 -ub 256 \
   --epochs 3 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o "$OUTG" > $D/train80.log 2>&1 &
LPID=$!

# liveness by log advancement (tasklist is unreliable); kill only by WINPID if the GPU wedges
WINPID=""
last_lines=0
stall=0
for i in $(seq 1 2400); do
  sleep 15
  if ! kill -0 $LPID 2>/dev/null; then break; fi
  if [ -z "$WINPID" ]; then
    WINPID=$(ps -W 2>/dev/null | awk -v m=$LPID '$1==m && tolower($0) ~ /llama-finetune/ {print $4}' | head -1)
  fi
  cur=$(tr '\r' '\n' < $D/train80.log 2>/dev/null | grep -ac 'data=')
  if [ "$cur" -eq "$last_lines" ]; then stall=$((stall+1)); else stall=0; last_lines=$cur; fi
  # 8 minutes with no progress at all = wedged (driver reset leaves the log frozen)
  if [ "$stall" -ge 32 ]; then
    date +"s4 WEDGED at %H:%M:%S (no log progress for 8 min), killing WINPID=$WINPID"
    [ -n "$WINPID" ] && taskkill //F //PID "$WINPID" 2>/dev/null
    break
  fi
done
wait $LPID 2>/dev/null
rc=$?
t1=$(date +%s)
date +"end   s4-train80 %Y-%m-%d %H:%M:%S"
echo "s4 rc=$rc wall=$(( t1-t0 ))s reverts=$(grep -ac 'REVERT iter' $D/train80.log)"
grep -a 'REVERT iter' $D/train80.log | tail -3
echo "--- best ---"
cat ${OUTG%.gguf}.best.gguf.meta 2>/dev/null
echo "--- epoch tails ---"
tr '\r' '\n' < $D/train80.log | grep -a 'data=' | tail -3
md5sum "$OUTG" ${OUTG%.gguf}.best.gguf 2>/dev/null
