#!/bin/bash
# Round 7 (2026-12-13 02:15, overnight): push the one positive result and find the boundary.
#
#  Round 6 result that this follows up: with guards + a long decay tail (2e-5 -> 5e-6 over 8 ep)
#  the 20-record lookup went from exact 1/20 (baseline) to **6/20 = 30%**, while n=100 stayed at
#  ln10 on both answer digits. So the question is no longer "can it learn" but "how far does it
#  go, and where does it break".
#
#  A. n=20, tail 2e-6, 160 ep   -> is the remaining gap still step size? (compare 30% at 5e-6/96ep)
#  B. n=50, tail 2e-6,  96 ep   -> first rung past the n=20 success
#  C. n=100, tail 2e-6, 64 ep   -> n=100 at ~4x the per-record dose of the round-6 arm (32 ep)
#
#  Criterion: exact vs the constant baseline (reported by eval_adapter.sh), and answer-digit CE
#  against ln10 = 2.303.  A plateau at 30% with a finer tail => step size is not the remaining
#  limit; then the next move is structural (program task), not more schedule.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round7.log
SENT=night1210/.keepawake_round7
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round7 start $(date) =="

    # ---- A. n=20, finer tail, longer ----
    step env GUARDS=1 TOKCE_EVERY=18 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 160 2e-5 n20tail2_160ep 32
    step bash night1210/eval_adapter.sh out_al_n20tail2_160ep.gguf night1210/dose20.txt n20tail2_160ep 20 --ctx

    # ---- B. n=50 ----
    step env GUARDS=1 TOKCE_EVERY=48 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose50.txt 96 2e-5 n50tail2_96ep 32
    step bash night1210/eval_adapter.sh out_al_n50tail2_96ep.gguf night1210/dose50.txt n50tail2_96ep 50 --ctx

    # ---- C. n=100, more dose than round 6 ----
    step env GUARDS=1 TOKCE_EVERY=98 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16.txt 64 2e-5 n100tail2_64ep 32
    step bash night1210/eval_adapter.sh out_al_n100tail2_64ep.gguf night1210/digit16.txt n100tail2_64ep 100 --ctx

    echo "== round7 end $(date) =="
} > "$LOG" 2>&1
