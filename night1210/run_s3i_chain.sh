#!/bin/bash
# Night 1210 / S3i: serialized chain for ①②④
#
#   A. rank 64, lr 1e-5, no revert, 4 ep   -> does the rank gain keep growing?
#      (rank8 1.4314/1.0649  rank32 1.1816/0.7985  then rank32 diverges at ep3-4, so the
#       only comparable window is ep1-2; rank64 is run 4 ep so its own divergence point is seen)
#   B. rank 32, lr 3e-6, FULL guard, 12 ep -> can a slower lr tame rank32 so it can go long,
#      and does it break the 0.51/0.394 floor and actually memorise?
#   C. digit   : index prompt + 100 arbitrary 3-digit answers (~1-2 tok)  -> variety at short length
#   D. prog100 : 100 program-trace records (answer ~3.5 tok)              -> real task, short answer
#   E. grid100 : 100 grid-nav records     (answer ~25 tok)                -> real task, long answer
#      C vs floor(0.039) isolates VARIETY; D vs E isolates LENGTH.
#
# Strictly serialized, single GPU job at a time, WINPID protocol, mutex check up front.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
PORT=18099
. $D/srvlib.sh
T0=$(date +%s)

if ps -W 2>/dev/null | grep -qE "llama-(finetune|server|perplexity)"; then
  echo "ABORT: another llama GPU process is running"
  ps -W 2>/dev/null | grep -E "llama-(finetune|server|perplexity)"
  exit 1
fi

train() { # tag corpus rank lr epochs guard(1=full,0=no-revert)
  local tag=$1 corpus=$2 rank=$3 lr=$4 ep=$5 guard=$6
  local extra=()
  if [ "$guard" = "1" ]; then
    extra=(GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10)
  fi
  date +"  start $tag %H:%M:%S"
  env "${extra[@]}" \
    GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
    GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
    GGML_OPT_SHUFFLE=1 \
    GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
    GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
    $L -m qwen35-08b-f16.gguf -f $corpus -c 256 -b 256 -ub 256 \
       --epochs "$ep" --val-split 0 -lr "$lr" -t 8 -ngl 99 --lora-r "$rank" \
       -o out_n1210_${tag}.gguf > $D/${tag}.log 2>&1
  echo "  rc=$? $(tr '\r' '\n' < $D/${tag}.log | grep -a 'data=' | tail -1)"
  python -I - "$D/${tag}.log" <<'PY'
import re, sys
t = open(sys.argv[1], encoding='utf-8', errors='replace').read().replace(chr(13), chr(10))
rows = [l for l in t.split(chr(10)) if re.search(r'data=\d+/\d+.*loss=', l)]
if rows:
    n = int(re.search(r'data=\d+/(\d+)', rows[0]).group(1))
    ends = []
    for i in range(n - 1, len(rows), n):
        v = re.search(r'loss=([^ ]+)', rows[i]).group(1).split('\u00b1')[0]
        ends.append(v)
    print('  epoch ends: ' + ' '.join(ends))
PY
  date +"  end   $tag %H:%M:%S"
}

evaltag() { # tag corpus per_family
  local tag=$1 corpus=$2 npf=$3
  srv_kill
  if ! srv_start "out_n1210_${tag}.gguf" "$D/srv_${tag}.log"; then echo "  eval-$tag SERVER FAIL"; return; fi
  python -I $D/eval_gen.py --corpus $corpus --out $D/gen_${tag}.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family "$npf" --n-predict 160 --tag "$tag" \
      > $D/gen_${tag}.stdout 2>&1
  srv_kill
  python -I $D/score_exact.py --jsonl $D/gen_${tag}.jsonl --out $D/score_${tag}.json > $D/score_${tag}.stdout 2>&1
  echo "  $(head -1 $D/score_${tag}.stdout)"
  python -I $D/score_gen.py --jsonl $D/gen_${tag}.jsonl --out $D/sem_${tag}.json > $D/sem_${tag}.stdout 2>&1
  python -I -c "
import json;d=json.load(open('$D/sem_${tag}.json',encoding='utf-8'))
print('    语义评分 acc=%.3f (%d/%d)'%(d['acc'],d['ok'],d['n']))
" 2>/dev/null
}

echo "###### S3i CHAIN START $(date +'%Y-%m-%d %H:%M:%S') ######"

echo ""
echo "== A. rank64, no revert, 4 ep =="
train rank64 $D/memo100.txt 64 0.00001 4 0

echo ""
echo "== B. rank32, lr 3e-6, full guard, 12 ep =="
train r32slow $D/memo100.txt 32 0.000003 12 1
evaltag r32slow $D/memo100.txt 12

echo ""
echo "== C. digit: index prompt + 100 arbitrary 3-digit answers, 8 ep =="
train digit $D/memo100_digit.txt 8 0.00001 8 1
evaltag digit $D/memo100_digit.txt 30

echo ""
echo "== D. prog100: 100 program records (short answers), 8 ep =="
train prog100 $D/memo100_prog100.txt 8 0.00001 8 1
evaltag prog100 $D/memo100_prog100.txt 30

echo ""
echo "== E. grid100: 100 grid records (long answers), 8 ep =="
train grid100 $D/memo100_grid100.txt 8 0.00001 8 1
evaltag grid100 $D/memo100_grid100.txt 30

srv_kill
echo ""
echo "###### S3i CHAIN DONE $(date +'%Y-%m-%d %H:%M:%S') total=$(( ($(date +%s)-T0)/60 ))min ######"
