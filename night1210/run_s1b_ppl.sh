#!/bin/bash
# S1b: stream perplexity matrix. Cheap, adapter-comparable, and historically the ONLY metric
# anyone reported - included so the new numbers can be lined up against the old ones, and so
# the gap between "stream PPL" and "can actually answer" is visible in one table.
#
# PPL is computed over a raw token stream: ~80% of those tokens are templated prompt text, so
# a low PPL mostly certifies "this adapter models the question template well".
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
B=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin
D=night1210

ppl() { # tag adapter corpus chunks
  local tag=$1 ad=$2 corpus=$3 chunks=$4
  local args=()
  [ -n "$ad" ] && args=(--lora "$ad")
  GGML_VK_OUT_PROD_F16=0 GGML_VK_FORCE_F32_ACC=1 \
    $B/llama-perplexity.exe -m qwen35-08b-f16.gguf -f "$corpus" -c 256 -b 256 -ub 256 \
      --chunks "$chunks" -ngl 99 -t 8 "${args[@]}" > $D/ppl_${tag}.log 2>&1
  echo "ppl-$tag $(tr '\r' '\n' < $D/ppl_${tag}.log | grep -a 'Final estimate' | tail -1)"
}

echo "=== S1b PPL matrix $(date +%H:%M:%S) ==="
ppl base_holdout20   ""                          $D/holdout20.txt 570
ppl dbest_holdout20  out_shuffle_d.best.gguf     $D/holdout20.txt 570
ppl d7best_holdout20 out_shuffle_d7.best.gguf    $D/holdout20.txt 570
ppl e5best_holdout20 out_e5_revert_ema.best.gguf $D/holdout20.txt 570

# OOD / in-distribution control: only for the two adapters worth comparing against base
for ad_tag in "base:" "e5best:out_e5_revert_ema.best.gguf"; do
  tag=${ad_tag%%:*}; ad=${ad_tag#*:}
  ppl "${tag}_indist" "$ad" $D/indist.txt 550
  ppl "${tag}_ood"    "$ad" $D/ood.txt    640
done
echo "=== S1b done $(date +%H:%M:%S) ==="
