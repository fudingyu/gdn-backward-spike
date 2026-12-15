#!/bin/bash
# Round 15 (2026-12-13 late): MemFT's question without new loss code — is the budget being spent
# on the items that need it?
#
#  From the training dumps we know each item's own answer CE (hard_split.py). Split the n=20 set
#  into the 11 hardest and the 7 easiest (2 items were never sampled by the once-per-epoch dump),
#  then train each subset ALONE with the same recipe (r=8, tail 2e-6, 160 ep, guards).
#
#  Consensus baseline for these subsets, from the n=20 run: it answered 3/11 of the hard items
#  ({0,10,11}) and 3/7 of the easy ones ({2,6,9}).
#
#  Pre-registered: hard-only going clearly above 3/11 (e.g. >=6/11) => concentration helps and
#  MemFT-style reweighting is worth implementing; hard-only stuck at ~3/11 while easy-only goes to
#  6-7/7 => the hard items are not budget-starved, they are the ones the adapter cannot bind.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round15.log
SENT=night1210/.keepawake_round15
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round15 start $(date) =="

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20_hard11.txt 160 2e-5 hard11_160ep 32
    step bash night1210/eval_adapter.sh out_al_hard11_160ep.gguf night1210/dose20_hard11.txt hard11_160ep 11 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20_easy7.txt 160 2e-5 easy7_160ep 32
    step bash night1210/eval_adapter.sh out_al_easy7_160ep.gguf night1210/dose20_easy7.txt easy7_160ep 7 --ctx

    echo "== round15 end $(date) =="
} > "$LOG" 2>&1
