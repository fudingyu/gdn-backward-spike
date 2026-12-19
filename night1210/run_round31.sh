#!/bin/bash
# Round 31 (2026-12-17/18): are Round 30's 30a/30b results held down by the local guards?
#   31a: 30a again, only change RTOL 0.10 -> 0.5                         (~2.5 h)
#   31b: 30b again, RTOL 0.5 + A_MAX 0.05 -> 0.20 + DW_MAX 1.6 -> 6.4    (~3.5 h)
# B_MAX stays 0.014. Everything else is identical to run_round30.sh.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 2"
LOG=night1210/round31.log
SENT=night1210/.keepawake_round31
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round31 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    # 31a: 30a with the revert tolerance relaxed 5x
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 RTOL=0.5 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_rtol05 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_rtol05.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_rtol05_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_rtol05.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_rtol05_train100 100

    # 31b: 30b with RTOL 0.5 and the A / delta-W caps relaxed 4x
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=128 CTX_PAD=128 RTOL=0.5 A_MAX=0.20 DW_MAX=6.4 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.005 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_trace_al.txt 10 2e-5 \
        prog1000_sl_trace_10ep_mask_prompt_loose 256
    step env NPRED=64 bash night1210/eval_adapter.sh \
        out_al_prog1000_sl_trace_10ep_mask_prompt_loose.gguf \
        night1210/prog100_unseen_sl_trace.txt prog1000_sl_trace_10ep_loose_unseen_sl 100
    step env NPRED=64 bash night1210/eval_adapter.sh \
        out_al_prog1000_sl_trace_10ep_mask_prompt_loose.gguf \
        night1210/prog1000_sl_trace_al.txt prog1000_sl_trace_10ep_loose_train100 100

    echo "-- score_prog_trace ($(date +%H:%M:%S))"
    python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_loose_unseen_sl.json
    echo "   rc=$?"
    python -I night1210/score_prog_trace.py night1210/sng_prog1000_sl_trace_10ep_loose_train100.json
    echo "   rc=$?"

    echo "== round31 end $(date) =="
} > "$LOG" 2>&1
