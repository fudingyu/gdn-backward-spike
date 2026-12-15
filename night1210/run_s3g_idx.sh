#!/bin/bash
# S3g: separate "the adapter cannot fit fine structure" from "the long templated prompt dilutes
# the answer signal".
#
# memo100_idx replaces each prompt with a 4-character unique index ("题0", "题1", ...) and keeps
# the answers verbatim. Answer tokens go from 27.7% of the text to 95.0%. If the model now
# memorises the 100 (index -> answer) pairs, the blocker was the loss being dominated by
# templated prompt tokens (an objective/reweighting problem). If it still cannot, the frozen f16
# base + LoRA simply cannot store this much fine structure, independent of the prompt.
#
# Same recipe otherwise (rank 8, full guard stack, lr 1e-5). 40 epochs because there are only
# 24 windows per epoch (2128 tokens), so 8 epochs would be far fewer steps than the 100-record
# runs.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210
PORT=18099
. $D/srvlib.sh

if ps -W 2>/dev/null | grep -qE "llama-(finetune|server|perplexity)"; then
  echo "ABORT: another llama GPU process is running"; exit 1
fi

TAG=idx
date +"start memo-$TAG %H:%M:%S"
GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
GGML_OPT_SHUFFLE=1 \
GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
GGML_OPT_REVERT_TOL=0.10 GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10 \
GGML_FT_BEST_CKPT=1 \
GGML_FT_BEST_CKPT_PATH=out_n1210_memo_${TAG}.best.gguf \
$L -m qwen35-08b-f16.gguf -f $D/memo100_idx.txt -c 256 -b 256 -ub 256 \
   --epochs 40 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r 8 \
   -o out_n1210_memo_${TAG}.gguf > $D/memo_${TAG}.log 2>&1
echo "rc=$? end $(date +%H:%M:%S)"
echo "per-epoch (last 10):"
tr '\r' '\n' < $D/memo_${TAG}.log | grep -a "data=0000024/0000024" | \
  sed -E 's/.*loss=([^ ]+).*/  \1/' | cat -n | tail -10
echo "best: $(cat out_n1210_memo_${TAG}.best.gguf.meta 2>/dev/null)"
echo "reverts: $(grep -ac 'REVERT iter' $D/memo_${TAG}.log)"

srv_kill
if srv_start "out_n1210_memo_${TAG}.best.gguf" "$D/srv_memo_${TAG}.log"; then
  python -I $D/eval_gen.py --corpus $D/memo100_idx.txt --out $D/gen_memo_${TAG}.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 12 --n-predict 160 --tag "memo_$TAG" \
      > $D/gen_memo_${TAG}.stdout 2>&1
  srv_kill
  python -I $D/score_exact.py --jsonl $D/gen_memo_${TAG}.jsonl --out $D/score_memo_${TAG}.json \
      > $D/score_memo_${TAG}.stdout 2>&1
  cat $D/score_memo_${TAG}.stdout
  python -I -c "
import json
rows=[json.loads(l) for l in open('$D/gen_memo_${TAG}.jsonl',encoding='utf-8')]
print('输出多样性: %d 条 -> %d 种'%(len(rows), len(set(r['gen'][:40] for r in rows))))
for r in rows[:3]: print('  金标:',repr(r['gold'][:50])); print('  生成:',repr(r['gen'][:50]))
"
else
  echo "eval SERVER FAIL"
fi
srv_kill
echo "=== S3g done $(date +%H:%M:%S) ==="
