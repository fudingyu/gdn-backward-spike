#!/bin/bash
# Round 30 (2026-12-17): prog pure straight-line generalization
#   Step 1: zero-training calibration of Round 28 adapter on same-distribution unseen_sl (~3 min)
#   Step 2 (30a): prog1000_sl_al 10ep MASK=1 ABS_TOL=0.002 (answer-only)
#   Step 3 (30b): prog1000_sl_trace_al 10ep MASK=1 ABS_TOL=0.005 (state trace, NPRED=64)
# Plan: docs/EXEC-MANUAL-ROUND30-ZCODE-2026-12-17.md
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 2"
LOG=night1210/round30.log
SENT=night1210/.keepawake_round30
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round30 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    # Step 1: Round 28 adapter on pure straight-line unseen (same distribution)
    step bash night1210/eval_adapter.sh out_al_prog100_al_96ep_mask_prompt.gguf \
        night1210/prog100_unseen_sl.txt r28_prog100_unseen_sl 100

    # Step 2: 30a answer-only
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_train100 100

    # Step 3: 30b trace
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=128 CTX_PAD=128 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.005 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_trace_al.txt 10 2e-5 \
        prog1000_sl_trace_10ep_mask_prompt 256
    step env NPRED=64 bash night1210/eval_adapter.sh \
        out_al_prog1000_sl_trace_10ep_mask_prompt.gguf \
        night1210/prog100_unseen_sl_trace.txt prog1000_sl_trace_10ep_unseen_sl 100
    step env NPRED=64 bash night1210/eval_adapter.sh \
        out_al_prog1000_sl_trace_10ep_mask_prompt.gguf \
        night1210/prog1000_sl_trace_al.txt prog1000_sl_trace_10ep_train100 100

    echo "-- score_prog_trace ($(date +%H:%M:%S))"
    python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_unseen_sl.json
    echo "   rc=$?"
    python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_train100.json
    echo "   rc=$?"

    echo "== round30 end $(date) =="
} > "$LOG" 2>&1
