#!/bin/bash
# Full-parameter fine-tuning control (CPU): is the wall the LoRA adapter's function class, or the
# optimisation / data? Same record-aligned corpus, same c=32 samples, same AdamW - only the
# trainable set changes (every weight instead of 204 rank-8 LoRA pairs).
#
# Why CPU: full f32 AdamW needs 13.5 GiB (weights + grads + m + v) and the iGPU has 7.93 GiB
# (HANDOFF-real-model-run P5). Why an F32 base: llama_set_param only marks F32 tensors trainable.
# The output is the whole model (F32); convert with
#   llama-quantize --allow-requantize out_full_<tag>.gguf out_full_<tag>_f16.gguf F16
# before serving (llama-server is started from the project directory by eval_adapter.sh).
#
# usage: run_full.sh <corpus.txt> <epochs> <lr> <tag>
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
CORPUS=$1; EP=$2; LR=$3; TAG=$4; CTX=32
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-cpu/bin/llama-finetune.exe

busy_wait() {
  for _ in $(seq 1 15); do
    busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
    [ "${busy:-1}" = "0" ] && return 0
    sleep 2
  done
  return 1
}
if ! busy_wait; then
  echo "GPU busy - another llama process is running" >&2
  exit 3
fi
[ -f qwen35-08b-f32.gguf ] || { echo "qwen35-08b-f32.gguf missing (llama-quantize qwen35-08b-f16.gguf it F32)" >&2; exit 4; }

NTOK=$(python -I -c "import sys;print(open(sys.argv[1],'rb').read().count(b'<|im_start|>user')*16)" "$CORPUS")
SPE=$(python -I -c "import sys;t=int(sys.argv[1]);c=int(sys.argv[2]);print((t-c-1)//(c//2))" "$NTOK" "$CTX")
LOG=night1210/full_$TAG.log
rm -f night1210/tokce_full_$TAG.txt

echo "run full/$TAG: corpus=$CORPUS tokens=$NTOK ctx=$CTX steps/epoch=$SPE epochs=$EP lr=$LR (full FT, CPU)"
env LLAMA_CTX_PAD="$CTX" GGML_OPT_TOKCE=night1210/tokce_full_$TAG.txt GGML_OPT_TOKCE_EVERY=$((SPE + 1)) \
"$L" -m qwen35-08b-f32.gguf -f "$CORPUS" -c "$CTX" -b "$CTX" -ub "$CTX" \
   --epochs "$EP" --val-split 0 -lr "$LR" -t 14 -o "out_full_$TAG.gguf" > "$LOG" 2>&1
rc=$?
echo "run full/$TAG: rc=$rc"
python -I - "$LOG" <<'PY'
import re, sys
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'replace').replace('\r', '\n')
rows = re.findall(r'data=0*(\d+)/0*(\d+) loss=([-\d.naN]+)', txt)
ep = [l for n, d, l in rows if n == d]
print('  epoch-end loss: ' + ' -> '.join(ep) if ep else '  (no progress lines)')
bad = [l for l in txt.split('\n') if 'rror' in l or 'ASSERT' in l or 'abort' in l.lower()]
for l in bad[:5]:
    print('  ' + l.strip()[:200])
PY
exit $rc
