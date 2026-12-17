#!/bin/bash
# Round 28 (2026-12-17 00:3x):
#   1. grid100_al_48ep_mask  : 48 ep, wt_flat_grid100_al.bin (24.7% zero: '的' padding), RESET_T=1
#        -> vs grid100_al_48ep unmasked = 0/100 (same epoch count)
#   2. prog100_al_96ep_mask_prompt : 96 ep, wt_flat_prog100_al.bin + MASK=1 (GGML_OPT_MASK_PROMPT=1)
#        + RESET_T=1 -> does masking the shared Chinese prompt too lift the 48/100 plateau?
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round28.log
SENT=night1210/.keepawake_round28
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round28 start $(date) =="

    step env GUARDS=1 TOKCE=0 RECLEN=192 CTX_PAD=128 \
        LLAMA_TRAIN_TOKEN_WT_FLAT=night1210/wt_flat_grid100_al.bin GGML_OPT_REVERT_RESET_T=1 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 48 2e-5 grid100_al_48ep_mask 384
    step env NPRED=128 bash night1210/eval_adapter.sh out_al_grid100_al_48ep_mask.gguf night1210/grid100_al.txt grid100_al_48ep_mask 100

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        LLAMA_TRAIN_TOKEN_WT_FLAT=night1210/wt_flat_prog100_al.bin GGML_OPT_REVERT_RESET_T=1 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 96 2e-5 prog100_al_96ep_mask_prompt 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_96ep_mask_prompt.gguf night1210/prog100_al.txt prog100_al_96ep_mask_prompt 100 --ctx

    echo "== round28 end $(date) =="
} > "$LOG" 2>&1
