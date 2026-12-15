#!/bin/bash
# Round 17 (2026-12-14 early morning): the cheapest lever the control arm just exposed.
#
#  Round 16 control: continuing the n=20 run from its 160-epoch adapter for 96 more epochs took
#  exact from 6/20 to **11/20** (NLL 3.41 -> 2.61). So the "plateau" at 160 epochs was not a ceiling.
#  This run trains from scratch for longer, to see how far it goes and whether the count keeps
#  growing or saturates at a higher level.
#
#    n20long_480ep  n=20, 480 ep (= 8160 steps), tail 2e-6, guards, TOKCE off
#    n50long_192ep  n=50, 192 ep (= 9024 steps), same recipe
#
#  Pre-registered: n=20 above 14/20 (70%) => memorisation keeps scaling with epochs and the earlier
#  capacity story is wrong; stuck ~11-13 => there is a higher plateau. n=50 above 15/50 => same.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round17.log
SENT=night1210/.keepawake_round17
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round17 start $(date) =="
    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 480 2e-5 n20long_480ep 32
    step bash night1210/eval_adapter.sh out_al_n20long_480ep.gguf night1210/dose20.txt n20long_480ep 20 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 192 2e-5 n50long_192ep 32
    step bash night1210/eval_adapter.sh out_al_n50long_192ep.gguf night1210/dose50.txt n50long_192ep 50 --ctx
    echo "== round17 end $(date) =="
} > "$LOG" 2>&1
