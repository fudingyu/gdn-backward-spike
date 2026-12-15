#!/bin/bash
# S3d: finish the memorisation test properly.
#
# Two corrections to the first attempt:
#  1. The guarded memo100 run was killed at epoch 17 of 40 (loss still falling: 0.65 -> 0.51),
#     so "cannot memorise" was premature. Re-run the FULL 40 epochs.
#  2. Guard-free training diverged to NaN at ~iter 255 even at lr 3e-5 (logits overflow), so the
#     gain caps are numerically necessary - the right probe is a RAISED cap, not no cap.
#
# Arms (same 100 records, same 40 epochs, lr 1e-5):
#   prod  : the production recipe (B 0.014 / A 0.05 / DW 1.6 / b-lr x0.25)   <- fair completion
#   wide  : same but caps x5 (B 0.07 / A 0.05 / DW 8.0) and full b-lr       <- is the cap binding?
#
# Decisive read-out: per-epoch loss trajectory + exact-match on the 100 training records.
# If 'prod' reaches near-zero loss and reproduces records, memorisation works and the earlier
# verdict was an artefact of the early kill. If only 'wide' does, the caps are the blocker.
# If neither does, the objective/architecture is.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
# Mutual exclusion: two finetune processes on one iGPU livelock (observed 12-11 13:38:
# both froze at iter 72). Refuse to start unless the GPU is clear.
if ps -W 2>/dev/null | grep -qE "llama-(finetune|server|perplexity)"; then
  echo "ABORT: another llama GPU process is running"; ps -W 2>/dev/null | grep -E "llama-(finetune|server|perplexity)"; exit 1
fi
D=night1210
PORT=18099
. $D/srvlib.sh

train_arm() { # tag extra_env...
  local tag=$1; shift
  date +"start memo-$tag %H:%M:%S"
  env "$@" \
    GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
    GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
    GGML_OPT_SHUFFLE=1 \
    GGML_FT_BEST_CKPT=1 \
    GGML_FT_BEST_CKPT_PATH=out_n1210_memo_${tag}.best.gguf \
    $L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
       --epochs 40 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
       -o out_n1210_memo_${tag}.gguf > $D/memo_${tag}.log 2>&1
  local rc=$?
  date +"end   memo-$tag %H:%M:%S rc=$rc"
  echo "per-epoch loss:"
  tr '\r' '\n' < $D/memo_${tag}.log | grep -a "data=0000138/0000138" | \
    sed -E 's/.*loss=([^ ]+).*/  \1/' | cat -n | tail -8
  echo "best ckpt: $(cat out_n1210_memo_${tag}.best.gguf.meta 2>/dev/null)"
}

eval_arm() { # tag
  local tag=$1
  srv_kill
  if srv_start "out_n1210_memo_${tag}.best.gguf" "$D/srv_memo_${tag}.log"; then
    python -I $D/eval_gen.py --corpus $D/memo100.txt --out $D/gen_memo_${tag}.jsonl \
        --url "http://127.0.0.1:$PORT" --per-family 12 --n-predict 160 --tag "memo_$tag" \
        > $D/gen_memo_${tag}.stdout 2>&1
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

echo "=== S3d memorisation, full 40 epochs $(date +%H:%M:%S) ==="

# prod: the production stack, unchanged, just run to completion
train_arm prod \
  GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
  GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
  GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10
eval_arm prod

# The raised-cap arm only matters if the production caps are what blocked memorisation.
ACC=$(python -I -c "import json;print(json.load(open('$D/score_memo_prod.json'))['acc'])" 2>/dev/null || echo 0)
echo "prod exact-match = $ACC"
if python -I -c "import sys;sys.exit(0 if float('$ACC') < 0.5 else 1)"; then
  echo ">> prod did NOT memorise -> running the raised-cap arm"
  train_arm wide \
    GGML_OPT_B_RENORM_MAX=0.07 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
    GGML_OPT_DW_RENORM_MAX=8.0 GGML_OPT_DW_EVERY=10 \
    GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10
  eval_arm wide
else
  echo ">> prod memorised -> the caps are NOT the blocker; wide arm skipped"
fi

echo "=== S3d done $(date +%H:%M:%S) ==="
