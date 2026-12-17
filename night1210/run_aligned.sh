#!/bin/bash
# Aligned-training wrapper: one record = one clean sequence start (see make_aligned.py).
#
# usage: run_aligned.sh <corpus.txt> <epochs> <lr> <tag> [ctx=32] [rank=8]
# env:   GUARDS=0  -> drop the renorm / revert guards (keep grad sanitize + abs limit)
#        TOKCE=0  -> no per-token CE dump
#        LLAMA_CTX_PAD is set to ctx (needs the _patch_ctxpad.py switch): the stock build pads
#        n_ctx to a multiple of 256, which turns -c 32 into 256 and breaks the training graph
#        TARGETS=<fragments>  -> --lora-targets (substring match), e.g. the gating-free set
#                                 TARGETS=ffn_,attn_q,attn_k,attn_v,attn_output,ssm_out
#        EXTRA="<finetune args>" -> passed through verbatim, e.g. a learning-rate schedule
#                                 EXTRA="-lr-min 1e-5 -decay-epochs 3"   (per-epoch exponential decay)
#
# ctx is also the batch: every record of the aligned corpora is 16 tokens, so one sample of
# ctx tokens holds ctx/16 records (32 -> 2 records per step, 256 -> 16).
#
# Per-token CE is dumped once per epoch, on the epoch's last step (GGML_OPT_TOKCE_EVERY is
# steps_per_epoch+1 because ggml-opt reports iter = step+1). Default off in the binary.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike

CORPUS=$1; EP=$2; LR=$3; TAG=$4; CTX=${5:-32}; RANK=${6:-8}
GUARDS=${GUARDS:-1}
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe

# The same iGPU cannot run two llama processes (they both freeze). A just-killed server lingers
# in the process list for a moment, so poll up to 30 s before declaring the GPU busy. Fail
# closed: if ps itself fails the count is empty and that counts as busy.
busy_wait() {
  for _ in $(seq 1 15); do
    busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
    [ "${busy:-1}" = "0" ] && return 0
    sleep 2
  done
  return 1
}
if ! busy_wait; then
  echo "GPU busy - another llama process is running (count=${busy:-ps failed})" >&2
  exit 3
fi

# every record of the aligned corpora is 16 tokens (RECLEN=96/192 for the padded real-task
# corpora); steps/epoch = floor((T - ctx - 1) / (ctx/2))
RECLEN=${RECLEN:-16}
NTOK=$(python -I -c "import sys;print(open(sys.argv[1],'rb').read().count(b'<|im_start|>user')*int(sys.argv[2]))" "$CORPUS" "$RECLEN")
SPE=$(python -I -c "import sys;t=int(sys.argv[1]);c=int(sys.argv[2]);print((t-c-1)//(c//2))" "$NTOK" "$CTX")
[ "$SPE" -gt 0 ] || { echo "no windows: tokens=$NTOK ctx=$CTX" >&2; exit 4; }

LOG=night1210/al_$TAG.log
rm -f night1210/tokce_$TAG.txt

G=()
if [ "$GUARDS" = "1" ]; then
  # Caps are parameterizable (defaults unchanged) so a rank sweep can keep the guard's *relative*
  # strength: DW_RENORM_MAX bounds the update norm, which grows with rank.
  G=(GGML_OPT_B_RENORM_MAX=${B_MAX:-0.014} GGML_OPT_A_RENORM_MAX=${A_MAX:-0.05} GGML_OPT_B_RENORM_EVERY=10
     GGML_OPT_DW_RENORM_MAX=${DW_MAX:-1.6} GGML_OPT_DW_EVERY=10
     GGML_OPT_REVERT_TOL=${RTOL:-0.10} GGML_OPT_REVERT_PATIENCE=3 GGML_OPT_REVERT_EVERY=10)
fi
TG=()
[ -n "${TARGETS:-}" ] && TG=(--lora-targets "$TARGETS")
# MASK=1: supervise only the answer + its <|im_end|> (needs the _patch_mask.py switch, default off)
M=()
[ "${MASK:-0}" = "1" ] && M=(GGML_OPT_MASK_PROMPT=1)
# EXTRA is split on whitespace into separate arguments (no quoting inside it)
X=()
[ -n "${EXTRA:-}" ] && X=($EXTRA)
T=()
if [ "${TOKCE:-1}" = "1" ]; then
  # TOKCE_EVERY=k overrides the once-per-epoch cadence (k counts ggml-opt iters, iter = step+1)
  T=(GGML_OPT_TOKCE=night1210/tokce_$TAG.txt GGML_OPT_TOKCE_EVERY="${TOKCE_EVERY:-$((SPE + 1))}")
fi

echo "run $TAG: corpus=$CORPUS tokens=$NTOK ctx=$CTX steps/epoch=$SPE epochs=$EP lr=$LR rank=$RANK guards=$GUARDS targets=${TARGETS:-default} mask=${MASK:-0} extra=${EXTRA:-}"
# one `env` for every assignment: an empty guards array must not leave a bare VAR=value as command
env "${G[@]}" "${T[@]}" "${M[@]}" \
GGML_OPT_SHUFFLE=1 GGML_OPT_SANITIZE_GRAD=1 GGML_OPT_GRAD_ABS_LIMIT=100 \
GGML_VK_FORCE_F32_ACC=1 GGML_VK_OUT_PROD_F16=0 LLAMA_CTX_PAD="${CTX_PAD:-$CTX}" \
"$L" -m qwen35-08b-f16.gguf -f "$CORPUS" -c "$CTX" -b "$CTX" -ub "$CTX" \
   --epochs "$EP" --val-split 0 -lr "$LR" -t 8 -ngl 99 --lora-r "$RANK" "${TG[@]}" "${X[@]}" \
   -o "out_al_$TAG.gguf" > "$LOG" 2>&1
rc=$?
echo "run $TAG: rc=$rc"
python -I - "$LOG" <<'PY'
import re, sys
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'replace').replace('\r', '\n')
rows = re.findall(r'data=0*(\d+)/0*(\d+) loss=([-\d.naN]+)', txt)
ep = [l for n, d, l in rows if n == d]
print('  epoch-end loss: ' + ' -> '.join(ep) if ep else '  (no progress lines)')
PY
# guard counters: the old `grep|sort|uniq -c|head -8` summary was useless (each guard line has a
# different iter so uniq is 1, and the many `train: ... acc=nan ...` lines crowded out the head).
for k in B_RENORM A_RENORM DW_RENORM REVERT; do
    printf '  %-9s %s\n' "$k" "$(grep -ac "$k" "$LOG")"
done
exit $rc
