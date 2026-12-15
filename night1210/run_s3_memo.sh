#!/bin/bash
# S3: memorization ceiling. 100 records x 40 epochs, tiny corpus, same recipe.
#   * if the model CANNOT memorise 100 records, the bottleneck is capacity/optimisation,
#     not data volume - and no amount of extra data or epochs will help.
#   * if it CAN, the bottleneck is generalisation and the next lever is data scale.
# Evaluation is generation exact-match on those same 50 records (the only honest way to ask
# "did it store them"), plus teacher-forced answer NLL.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
PORT=18099
. $D/srvlib.sh

date +"start s3-memo %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
$L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
   --epochs 40 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_n1210_memo100.gguf > $D/memo100.log 2>&1
rc=$?
date +"end   s3-memo %H:%M:%S rc=$rc"
echo "final: $(tr '\r' '\n' < $D/memo100.log | grep -a 'loss=' | tail -1)"
echo "reverts: $(grep -ac 'REVERT iter' $D/memo100.log)"

AD=out_n1210_memo100.best.gguf
[ -f "$AD" ] || AD=out_n1210_memo100.gguf
srv_kill
if srv_start "$AD" "$D/srv_memo.log"; then
  python -I $D/eval_gen.py --corpus $D/memo100.txt --out $D/gen_memo.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 0 --n-predict 320 --tag memo
  srv_kill
  python -I $D/score_gen.py --jsonl $D/gen_memo.jsonl --out $D/score_memo.json > $D/score_memo.stdout 2>&1
  python -I - <<'PY'
import json
d=json.load(open('night1210/score_memo.json',encoding='utf-8'))
print('MEMO exact-match: %.3f (%d/%d)'%(d['acc'],d['ok'],d['n']))
for k,v in sorted(d['families'].items()):
    print('   %-5s %d/%d = %.2f  %s'%(k,v['ok'],v['n'],v['acc'],v['reasons']))
PY
else
  echo "s3-memo: server failed"
fi
srv_kill
