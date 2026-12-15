#!/bin/bash
# Round 19 (2026-12-14 morning): extend the epoch-response curve at fixed n=50.
#
#  n=50 response so far: 96 ep -> 9/50 (18%), 192 ep -> 27/50 (54%). Same recipe, only epochs.
#  This adds 384 ep to see whether the curve keeps climbing or saturates near 54%.
#
#  Pre-registered: >= 36/50 (72%) => still climbing, worth pushing n=100 further too;
#  27..32 => plateau near 54-64%; below 27 => the 192-ep point was a lucky run (check seeds).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round19.log
SENT=night1210/.keepawake_round19
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round19 start $(date) =="
    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 384 2e-5 n50ep384_384ep 32
    step bash night1210/eval_adapter.sh out_al_n50ep384_384ep.gguf night1210/dose50.txt n50ep384_384ep 50 --ctx
    echo "== round19 end $(date) =="
} > "$LOG" 2>&1
