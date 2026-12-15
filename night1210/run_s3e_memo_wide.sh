#!/bin/bash
# S3e: which lever blocks memorisation - the gain cap, or the trust-region revert guard?
#
# Evidence pointing at each:
#   * gain cap: every target sits at exactly ||dW||_F = 1.600 (the DW_RENORM_MAX) - the adapter
#     has been running on the boundary of its allowed sphere for the whole run.
#   * revert guard: the 12-10 memo run fired 11 reverts in 2400 iters (~1 per 220), each one
#     restoring params AND zeroing AdamW momentum, i.e. throwing away accumulated progress.
# Dropping the caps entirely is NOT an option: guard-free training diverged to NaN at iter ~255
# even at lr 3e-5 (logits overflow), so the caps are numerically necessary.
#
# One arm: caps x5 (B 0.07 / DW 8.0) + revert DISABLED, 25 epochs.
#   memorises -> the ceiling is a guard artefact, and the fix is "raised caps + no trust region"
#                for fitting runs, keeping the revert guard only for long stable runs
#   still fails -> the ceiling is rank-8 capacity or the objective, and data scale is irrelevant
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

TAG=x5norv
date +"start memo-$TAG %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.07 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=8.0 GGML_OPT_DW_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
GGML_FT_BEST_CKPT_PATH=out_n1210_memo_${TAG}.best.gguf \
$L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
   --epochs 25 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_n1210_memo_${TAG}.gguf > $D/memo_${TAG}.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
echo "per-epoch loss:"
tr '\r' '\n' < $D/memo_${TAG}.log | grep -a "data=0000138/0000138" | \
  sed -E 's/.*loss=([^ ]+).*/  \1/' | cat -n | tail -10
echo "best: $(cat out_n1210_memo_${TAG}.best.gguf.meta 2>/dev/null)"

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
echo "=== S3e done $(date +%H:%M:%S) ==="
