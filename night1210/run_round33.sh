#!/bin/bash
# Round 33 (2026-12-18): the lr schedule. Local 30a/31a/31b/32a/32b all used
#   -lr-min 2e-6 -decay-epochs 2  -> lr was 2e-5 only in epoch 0, 6.3e-6 in epoch 1,
#   and pinned at 2e-6 for epochs 2..9 (80% of the run). 4090D A2 (93/100) decayed over all 10.
#   33a: 30a with ONLY -decay-epochs 2 -> 10 (single variable)                    (~2.5 h)
#   33b: only if 33a improves but does not catch up: + gating-free TARGETS + RTOL=0.5 + B_MAX=0.10
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 10"
LOG=night1210/round33.log
SENT=night1210/.keepawake_round33
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round33 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    # 33a: single variable = lr decay spread over all 10 epochs
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_decay10 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_decay10.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_decay10_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_decay10.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_decay10_train100 100

    echo "== round33 end $(date) =="
} > "$LOG" 2>&1
