#!/bin/bash
# Round 29 (2026-12-17): grid100_al 48 ep with MASK=1 (answer-only supervision; the thing that
# lifted prog100 from 48 -> 98). No wt_flat needed: the MASK_PROMPT mask returns to st=0 after
# <|im_end|>, so the '的' padding is masked too. RTOL=0.10 kept to match prog100.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round29.log
SENT=night1210/.keepawake_round29
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round29 start $(date) =="

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=192 CTX_PAD=128 \
        GGML_OPT_REVERT_RESET_T=1 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 48 2e-5 grid100_al_48ep_mask_prompt 384
    step env NPRED=128 bash night1210/eval_adapter.sh out_al_grid100_al_48ep_mask_prompt.gguf night1210/grid100_al.txt grid100_al_48ep_mask_prompt 100

    echo "== round29 end $(date) =="
} > "$LOG" 2>&1
