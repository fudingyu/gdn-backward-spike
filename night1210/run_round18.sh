#!/bin/bash
# Round 18 (2026-12-14 night): two questions opened by the long-run result.
#
#  Round 17: n=20 480 ep -> 16/20 (80%), n=50 192 ep -> 27/50 (54%). Both were "impossible" at
#  96-160 ep. So the earlier capacity/slot statements were training-length artefacts.
#
#    A. n=100, 256 ep (~24.8k steps)  -> does 100-pair memorisation also scale with epochs?
#       Baseline at 64 ep was 1/100. Pre-registered: >=30/100 => yes, the whole "lookup is
#       impossible" story is dead; <=5 => n=100 is a different regime (rank/epoch budget).
#
#    B. r=64, n=50, 192 ep            -> the rank comparison was made at 96 ep, where r=8 got 9/50
#       and r=64 got 2/50. At 192 ep r=8 gets 27/50. Does r=64 catch up? Pre-registered: r=64 >= r=8
#       (27) => the "higher rank is worse" result was also an epoch artefact; r=64 << 27 => it is real.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round18.log
SENT=night1210/.keepawake_round18
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round18 start $(date) =="

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16.txt 256 2e-5 n100long_256ep 32
    step bash night1210/eval_adapter.sh out_al_n100long_256ep.gguf night1210/digit16.txt n100long_256ep 100 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 192 2e-5 n50r64long_192ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64long_192ep.gguf night1210/dose50.txt n50r64long_192ep 50 --ctx

    echo "== round18 end $(date) =="
} > "$LOG" 2>&1
