#!/bin/bash
# S3f: is rank 8 the binding constraint on memorisation?
#
# Rationale: with the production guard stack every target's ||dW||_F sits exactly at the
# DW_RENORM_MAX cap (measured 1.600 on memo100), so the adapter's *magnitude* is fixed. What
# rank controls is the number of independent directions available inside that sphere. If 100
# training records are unlearnable at rank 8 but learnable at rank 32, the ceiling is capacity
# (direction count), not the guard and not the backend - and that is an ML-side fix.
#
# Everything else is held fixed vs the prod/CPU runs: same corpus (memo100), same guards,
# same lr, same 8 epochs, same shuffle. Only --lora-r changes 8 -> 32.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
PORT=18099
. $D/srvlib.sh

if ps -W 2>/dev/null | grep -qE "llama-(finetune|server|perplexity)"; then
  echo "ABORT: another llama GPU process is running"
  ps -W 2>/dev/null | grep -E "llama-(finetune|server|perplexity)"
  exit 1
fi

for RANK in 32; do
  TAG="r${RANK}"
  date +"start memo-$TAG %H:%M:%S"
  GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
  GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
  GGML_OPT_SHUFFLE=1 \
  GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
  GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
  GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
  GGML_FT_BEST_CKPT=1 \
  GGML_FT_BEST_CKPT_PATH=out_n1210_memo_${TAG}.best.gguf \
  $L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
     --epochs 8 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r $RANK \
     -o out_n1210_memo_${TAG}.gguf > $D/memo_${TAG}.log 2>&1
  echo "rc=$? end $(date +%H:%M:%S)"
  echo "per-epoch:"
  tr '\r' '\n' < $D/memo_${TAG}.log | grep -a "data=0000138/0000138" | \
    sed -E 's/.*loss=([^ ]+).*/  \1/' | cat -n
  echo "best: $(cat out_n1210_memo_${TAG}.best.gguf.meta 2>/dev/null)"
  echo "reverts: $(grep -ac 'REVERT iter' $D/memo_${TAG}.log)"

  srv_kill
  if srv_start "out_n1210_memo_${TAG}.best.gguf" "$D/srv_memo_${TAG}.log"; then
    python -I $D/eval_gen.py --corpus $D/memo100.txt --out $D/gen_memo_${TAG}.jsonl \
        --url "http://127.0.0.1:$PORT" --per-family 12 --n-predict 160 --tag "memo_$TAG" \
        > $D/gen_memo_${TAG}.stdout 2>&1
    srv_kill
    python -I $D/score_gen.py --jsonl $D/gen_memo_${TAG}.jsonl \
        --out $D/score_memo_${TAG}.json > $D/score_memo_${TAG}.stdout 2>&1
    python -I - "$D/score_memo_${TAG}.json" "$TAG" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
print('MEMO[%s] exact-match %.3f (%d/%d)'%(sys.argv[2], d['acc'], d['ok'], d['n']))
for k,v in sorted(d['families'].items()):
    print('   %-5s %d/%d = %.2f %s'%(k,v['ok'],v['n'],v['acc'],v['reasons']))
PY
  else
    echo "eval SERVER FAIL"
  fi
  srv_kill
done
echo "=== S3f done $(date +%H:%M:%S) ==="
