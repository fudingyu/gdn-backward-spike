#!/bin/bash
# Round 20 (2026-12-14 morning): the n=100 point at the same step budget as n=50's 82%.
#
#  Learned items vs training steps so far (r=8, tail 2e-6, guards, c=32):
#    n=20 : 8160/13632/24480 steps -> 6/11/16 items
#    n=50 : 4512/9024/18048 steps -> 9/27/41 items  (~2.2 items per 1000 steps)
#    n=100: 6208/24832 steps      -> 1/14 items     (~0.6-1.6 per 1000)
#  This run gives n=100 ~37k steps (384 ep) to see whether it follows the same slope or stays
#  much lower (which would say the per-item price grows with n).
#
#  Pre-registered: >= 30/100 => n=100 is on the same price list (roughly 0.8-1 item per 1000
#  steps); <= 15 => the price per item grows with n and the "same slope" reading is wrong.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round20.log
SENT=night1210/.keepawake_round20
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round20 start $(date) =="
    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16.txt 384 2e-5 n100long_384ep 32
    step bash night1210/eval_adapter.sh out_al_n100long_384ep.gguf night1210/digit16.txt n100long_384ep 100 --ctx
    echo "== round20 end $(date) =="
} > "$LOG" 2>&1
