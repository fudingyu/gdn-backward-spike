#!/bin/bash
# S5: full metric sweep on the freshly trained adapter (and on e5best as the incumbent),
# so the new deliverable is comparable on every axis that matters:
#   stream PPL (holdout/indist/ood) | answer-only NLL | discriminative top1 | generation acc
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
B=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin
D=night1210
PORT=18099
. $D/srvlib.sh
AD=out_n1210_train80.best.gguf
[ -f "$AD" ] || AD=out_n1210_train80.gguf
if [ ! -f "$AD" ]; then echo "S5: no trained adapter, skipping"; exit 0; fi
echo "S5 adapter: $AD  md5=$(md5sum "$AD" | cut -d' ' -f1)"

echo "--- S5a stream PPL ---"
for set in holdout20 indist ood; do
  GGML_VK_OUT_PROD_F16=0 GGML_VK_FORCE_F32_ACC=1 \
    $B/llama-perplexity.exe -m qwen35-08b-f16.gguf -f $D/$set.txt -c 256 -b 256 -ub 256 \
      --chunks 900 -ngl 99 -t 8 --lora "$AD" > $D/ppl_new_$set.log 2>&1
  echo "ppl-new_$set $(tr '\r' '\n' < $D/ppl_new_$set.log | grep -a 'Final estimate' | tail -1)"
done

echo "--- S5b answer-only NLL (paired) ---"
srv_kill
if srv_start "$AD" "$D/srv_new_nll.log"; then
  python -I $D/eval_nll.py --corpus $D/holdout20.txt --out $D/nllp_new.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 30 --paired --tag new 2>&1 | tail -6
  srv_kill
else
  echo "S5b server failed"
fi

echo "--- S5c discriminative ---"
srv_kill
if srv_start "$AD" "$D/srv_new_disc.log"; then
  python -I $D/eval_disc.py --corpus $D/holdout20.txt --out $D/disc_new.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 12 --k 4 --tag new 2>&1 | tail -6
  srv_kill
else
  echo "S5c server failed"
fi

echo "--- S5d generation exact-match ---"
for set in holdout20 ood; do
  srv_kill
  if srv_start "$AD" "$D/srv_new_gen_$set.log"; then
    python -I $D/eval_gen.py --corpus $D/$set.txt --out $D/gen_new_$set.jsonl \
        --url "http://127.0.0.1:$PORT" --per-family 40 --n-predict 320 --tag new_$set \
        > $D/gen_new_$set.stdout 2>&1
    srv_kill
    python -I $D/score_gen.py --jsonl $D/gen_new_$set.jsonl --out $D/score_new_$set.json \
        > $D/score_new_$set.stdout 2>&1
    python -I - "$D/score_new_$set.json" "$set" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
print('gen-new_%s acc=%.3f (%d/%d)'%(sys.argv[2], d['acc'], d['ok'], d['n']))
for k,v in sorted(d['families'].items()):
    print('   %-5s %d/%d = %.2f %s'%(k,v['ok'],v['n'],v['acc'],v['reasons']))
PY
  else
    echo "S5d $set server failed"
  fi
done
srv_kill
echo "S5 done $(date +%H:%M:%S)"
