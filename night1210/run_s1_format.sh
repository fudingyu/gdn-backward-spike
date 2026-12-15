#!/bin/bash
# S1: format-vs-content control for FOUR adapters (e5best, d7best, dbest, base).
# Same 120 records, same prompts, same answer format; only the answer CONTENT is permuted
# within each family. A loss that cannot tell the two apart is a format metric.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210

one() { # tag adapter corpus
  local tag=$1 ad=$2 corpus=$3 log=$D/nll_$1.log
  date +"start nll-$tag %H:%M:%S"
  if [ -n "$ad" ]; then
    GGML_FT_APPLY_LORA="$ad" GGML_OPT_SANITIZE_GRAD=1 GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
    $L -m qwen35-08b-f16.gguf -f "$corpus" -c 256 -b 256 -ub 256 --epochs 1 --val-split 0 \
       -lr 1e-9 -t 8 -ngl 99 --lora-r 8 -o $D/tmp_$tag.gguf > "$log" 2>&1
  else
    GGML_OPT_SANITIZE_GRAD=1 GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
    $L -m qwen35-08b-f16.gguf -f "$corpus" -c 256 -b 256 -ub 256 --epochs 1 --val-split 0 \
       -lr 1e-9 -t 8 -ngl 99 --lora-r 8 -o $D/tmp_$tag.gguf > "$log" 2>&1
  fi
  local rc=$?
  echo "nll-$tag rc=$rc $(tr '\r' '\n' < "$log" | grep -a 'loss=' | tail -1 | sed 's/.*loss=/loss=/')"
  date +"end   nll-$tag %H:%M:%S"
}

echo "=== S1 format/content control $(date +%H:%M:%S) ==="
for m in "base:" "dbest:out_shuffle_d.best.gguf" "d7best:out_shuffle_d7.best.gguf" "e5best:out_e5_revert_ema.best.gguf"; do
  tag=${m%%:*}; ad=${m#*:}
  one "${tag}_real" "$ad" $D/nll120_real.txt
  one "${tag}_shuf" "$ad" $D/nll120_shuffled.txt
done
echo "=== S1 done $(date +%H:%M:%S) ==="
python -I - <<'PY'
import re, glob, os
D='night1210'
def loss(p):
    t=open(p,encoding='utf-8',errors='replace').read().replace('\r','\n')
    m=[l for l in t.split('\n') if 'loss=' in l]
    if not m: return None
    return float(re.search(r'loss=([0-9.]+)', m[-1]).group(1))
print('%-10s %8s %8s %8s' % ('adapter','real','shuf','delta%'))
for tag in ('base','dbest','d7best','e5best'):
    a=loss('%s/nll_%s_real.log'%(D,tag)); b=loss('%s/nll_%s_shuf.log'%(D,tag))
    if a and b:
        print('%-10s %8.5f %8.5f %7.2f%%' % (tag, a, b, 100*(b-a)/a))
    else:
        print('%-10s MISSING %s %s' % (tag, a, b))
PY
