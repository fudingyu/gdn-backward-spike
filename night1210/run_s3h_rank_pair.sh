#!/bin/bash
# S3h: clean, matched rank test. Fixes the flaw in the earlier rank-32 arm.
#
# The earlier arm compared rank32@lr1e-5 against rank8@lr1e-5 *with the revert guard on*, and
# rank32 hit the guard repeatedly (13 reverts, loss oscillating 0.80 -> 1.45 -> 1.38). That
# confounds "rank is not the limit" with "the guard fought rank 32".
#
# This arm holds EVERYTHING constant except rank, and removes the one thing that differed:
#   * same corpus (memo100), same lr (1e-5), same caps, same epochs
#   * REVERT_TOL=0 for BOTH arms  -> no trust-region interference in either
#   * only 4 epochs -> both arms are still in the ascending phase (with the guard off the rank-8
#     run only degrades around epoch 7), so the comparison is not contaminated by divergence
#
# Read-out: per-epoch loss of rank8 vs rank32 side by side. If rank32 is consistently lower,
# the function class is rank-limited. If not, rank is not the binding constraint.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
D=night1210

if ps -W 2>/dev/null | grep -qE "llama-(finetune|server|perplexity)"; then
  echo "ABORT: another llama GPU process is running"; exit 1
fi

for RANK in 8 32; do
  TAG="m${RANK}"
  date +"start $TAG %H:%M:%S"
  GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
  GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 \
  GGML_OPT_SHUFFLE=1 \
  GGML_OPT_B_RENORM_MAX=0.014 GGML_OPT_A_RENORM_MAX=0.05 GGML_OPT_B_RENORM_EVERY=10 \
  GGML_OPT_DW_RENORM_MAX=1.6 GGML_OPT_DW_EVERY=10 \
  $L -m qwen35-08b-f16.gguf -f $D/memo100.txt -c 256 -b 256 -ub 256 \
     --epochs 4 --val-split 0 -lr 0.00001 -t 8 -ngl 99 --lora-r $RANK \
     -o out_n1210_${TAG}.gguf > $D/${TAG}.log 2>&1
  echo "rc=$? $(tr '\r' '\n' < $D/${TAG}.log | grep -a 'data=' | tail -1)"
done

echo ""
echo "=== rank8 vs rank32（同 lr、同无回滚、同 4 epoch）==="
python -I - <<'PY'
import re
def ends(p, n=4):
    t = open(p, encoding='utf-8', errors='replace').read().replace(chr(13), chr(10))
    v = [float(m.group(3)) for m in
         (re.search(r'data=(\d+)/(\d+).*loss=([0-9.]+)', l) for l in t.split(chr(10))) if m]
    return [v[(e+1)*138-1] for e in range(min(n, len(v)//138))]
a = ends('night1210/m8.log')
b = ends('night1210/m32.log')
print('%-6s %10s %10s %9s' % ('epoch', 'rank8', 'rank32', 'r32 vs r8'))
for i, (x, y) in enumerate(zip(a, b), 1):
    print('%-6d %10.5f %10.5f %8.2f%%' % (i, x, y, 100*(y-x)/x))
PY
echo "=== S3h done $(date +%H:%M:%S) ==="
