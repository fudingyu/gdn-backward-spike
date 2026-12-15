#!/bin/bash
# Round 8 (2026-12-13 03:30, overnight): the structural control that Round 7 says to run.
#
#  Round 7: n=20 plateaued at exact 6/20 (30%) even with a finer tail (2e-6) and 160 ep, so step
#  size is no longer the limiter.  n=50 reached 9/50 (18%), n=100 1/100 (1%) -- a graded capacity
#  curve, not a hard wall.
#
#  The remaining question is *what kind of mapping* the adapter can learn.  arith16 is the minimal
#  pair with digit16: same 16-token records, same template, same 3-token answer (000-018), same
#  100 records, same recipe -- the ONLY difference is that the answer is COMPUTABLE from the
#  prompt (000+005 -> 005) instead of an arbitrary lookup.
#
#  If arith16 >> digit16, the wall is "no arbitrary lookup circuit", not "cannot write detail".
#  If both fail, the wall is the 2-digit conditional output itself.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round8.log
SENT=night1210/.keepawake_round8
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round8 start $(date) =="

    # equal exposure with the digit16 tail2 64-ep cell (1/100)
    step env GUARDS=1 TOKCE_EVERY=98 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/arith16.txt 64 2e-5 arith64 32
    step bash night1210/eval_adapter.sh out_al_arith64.gguf night1210/arith16.txt arith64 100 --ctx

    # longer, in case it is learning slowly
    step env GUARDS=1 TOKCE_EVERY=98 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/arith16.txt 96 2e-5 arith96 32
    step bash night1210/eval_adapter.sh out_al_arith96.gguf night1210/arith16.txt arith96 100 --ctx

    echo "== round8 end $(date) =="
} > "$LOG" 2>&1
