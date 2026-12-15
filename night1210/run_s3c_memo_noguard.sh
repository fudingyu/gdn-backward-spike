#!/bin/bash
# S3c: memorization ceiling, GUARD-FREE arms.
#
# Why: the first memo100 run used the full production guard stack
#   B_RENORM_MAX=0.014 / A_RENORM_MAX=0.05 / DW_RENORM_MAX=1.6 / B_LR_SCALE=0.25
# which by design caps the adapter's effective gain (||dW||_F <= 1.6 per target). If
# memorising 100 records needs more gain than the caps allow, that run cannot separate
# "not enough capacity" from "the guards forbade it".
#
# Two arms, same 100 records, 20 epochs each:
#   A: rank 8,  no renorm caps, no b-lr scaling, lr 3e-5   -> guards vs capacity
#   B: rank 32, same as A                                  -> rank vs objective
# lr note: 1e-4 diverged at epoch 2 (loss 8.7) - the caps existed for a reason. 3e-5 is
# 3x the production a-lr and 12x the production b-lr, enough to escape the 0.014 b-cap.
# If A memorises, the guards were the blocker. If only B does, rank is. If neither does,
# the objective/architecture is the blocker and data scale is irrelevant.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
PORT=18099
. $D/srvlib.sh

train_arm() { # tag rank lr epochs
  local tag=$1 rank=$2 lr=$3 ep=$4
  date +"start memo-$tag %H:%M:%S"
  GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
  GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
  GGML_OPT_SHUFFLE=1 \
  GGML_FT_BEST_CKPT=1 \
  $L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
     --epochs "$ep" --val-split 0 -lr "$lr" -t 8 -ngl 99 --lora-r "$rank" \
     -o out_n1210_memo_${tag}.gguf > $D/memo_${tag}.log 2>&1
  local rc=$?
  date +"end   memo-$tag %H:%M:%S rc=$rc"
  echo "final: $(tr '\r' '\n' < $D/memo_${tag}.log | grep -a 'loss=' | tail -1)"
  echo "per-epoch:"
  tr '\r' '\n' < $D/memo_${tag}.log | grep -a "data=0000138/0000138" | \
    sed -E 's/.*loss=([0-9.]+).*/  epoch loss=\1/' | tail -4
  cat out_n1210_memo_${tag}.best.gguf.meta 2>/dev/null
}

eval_arm() { # tag
  local tag=$1
  srv_kill
  if srv_start "out_n1210_memo_${tag}.best.gguf" "$D/srv_memo_${tag}.log"; then
    python -I $D/eval_gen.py --corpus $D/memo100.txt --out $D/gen_memo_${tag}.jsonl \
        --url "http://127.0.0.1:$PORT" --per-family 12 --n-predict 160 --tag "memo_$tag"
    srv_kill
    python -I $D/score_gen.py --jsonl $D/gen_memo_${tag}.jsonl \
        --out $D/score_memo_${tag}.json > $D/score_memo_${tag}.stdout 2>&1
    python -I - "$D/score_memo_${tag}.json" "$tag" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
print('MEMO[%s] exact-match %.3f (%d/%d)'%(sys.argv[2], d['acc'], d['ok'], d['n']))
for k,v in sorted(d['families'].items()):
    print('   %-5s %d/%d = %.2f %s'%(k,v['ok'],v['n'],v['acc'],v['reasons']))
PY
  else
    echo "eval-$tag SERVER FAIL"
  fi
  srv_kill
}

echo "=== S3c guard-free memorization $(date +%H:%M:%S) ==="
train_arm r8_nog  8  0.00003 20
eval_arm  r8_nog
train_arm r32_nog 32 0.00003 20
eval_arm  r32_nog
echo "=== S3c done $(date +%H:%M:%S) ==="
