#!/bin/bash
# Round 12 (2026-12-13): leave the low-rank region. The rank sweep so far only covered 8/16/32,
# all of which are low-rank for an arbitrary key->value task (MoRA 2405.12130: UUID probe at
# 10k pairs gives LoRA r=8 10%, r=256 70.6%, full FT 100%; our n=20/r=8 is 6/20 = 30%, same
# ballpark). alpha = 2*rank in this tool, so the applied scale (alpha/rank = 2.0) is constant
# across ranks -- the comparison is clean.
#
#  Baseline to beat: n=50, r=8, 96 ep -> exact 9/50 = 18% (constant baseline 1/50).
#  Rungs: n=50 with rank 64 and rank 128, same recipe (guards, 2e-5 -> 2e-6 over 16 ep, 96 ep).
#
#  Pre-registered: r=64 clearly above 9/50 (say >=15/50) => rank is the capacity lever and the
#  "rank is not a lever" statement only held for 8..32; flat ~9/50 => the limit is not rank.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round12.log
SENT=night1210/.keepawake_round12
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round12 start $(date) =="

    step env GUARDS=1 TOKCE_EVERY=48 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 96 2e-5 n50r64_96ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64_96ep.gguf night1210/dose50.txt n50r64_96ep 50 --ctx

    step env GUARDS=1 TOKCE_EVERY=48 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 96 2e-5 n50r128_96ep 32 128
    step bash night1210/eval_adapter.sh out_al_n50r128_96ep.gguf night1210/dose50.txt n50r128_96ep 50 --ctx

    echo "== round12 end $(date) =="
} > "$LOG" 2>&1
