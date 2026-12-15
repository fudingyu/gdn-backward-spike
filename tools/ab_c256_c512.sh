#!/bin/bash
# Interleaved A/B: c=256 vs c=512, 5ep toy_5x, current default stack (async+l-tile+cache-on-256).
# Cache guard auto-disables at c=512 (documented conservative guard); both arms same code path otherwise.
set -u
cd "$(dirname "$0")/.."
F=./llama-finetune_new.exe
run() { # $1=c  $2=tag
  local c=$1 tag=$2
  "$F" -m qwen35-08b-f16.gguf -f toy_5x.txt -c $c -b $c -ub $c \
     --epochs 5 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o /tmp/ab_${tag}.gguf \
     > /tmp/ab_${tag}.log 2>&1
  local wall=$(grep -oE 't=[0-9:.]+' /tmp/ab_${tag}.log | tail -1)
  local md5=$(python -c "import hashlib;print(hashlib.md5(open('/tmp/ab_${tag}.gguf','rb').read()).hexdigest()[:8])" 2>/dev/null)
  local loss=$(grep -oE 'loss=[0-9.]+' /tmp/ab_${tag}.log | tail -1)
  echo "$tag c=$c last_t=$wall $loss md5=$md5"
}
# warmup (pipeline compile, cache fill) excluded from comparisons
"$F" -m qwen35-08b-f16.gguf -f toy_one.txt -c 256 -b 256 -ub 256 --epochs 1 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o /tmp/warm.gguf >/dev/null 2>&1
echo "=== A/B/A/B interleaved, 5ep toy_5x ==="
for i in 1 2; do
  run 256 "a$i"
  run 512 "b$i"
done
echo "=== done ==="
