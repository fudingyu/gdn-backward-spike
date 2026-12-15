#!/bin/bash
# Round 9 (2026-12-13 05:00): is the "6 of 20" lookup budget set by the LoRA rank?
#
#  Round 6-8 established: with guards + a long tail, n=20 learns 6/20 (30%) arbitrary mappings,
#  n=50 9/50, n=100 1/100, while a *computable* mapping (arith16) reaches 100/100 with the same
#  rank-8 adapter. So the adapter can write detail; the open question is whether the lookup
#  budget is a rank limit (cheap to raise) or a property of the 0.8B base (not cheap).
#
#  Same corpus (dose20), same recipe (guards, 2e-5 -> 2e-6 over 16 epochs), 96 ep, only the rank
#  changes: 16 and 32 against the rank-8 baseline of 6/20.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round9.log
SENT=night1210/.keepawake_round9
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round9 start $(date) =="

    step env GUARDS=1 TOKCE_EVERY=18 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20r16_96ep 32 16
    step bash night1210/eval_adapter.sh out_al_n20r16_96ep.gguf night1210/dose20.txt n20r16_96ep 20 --ctx

    step env GUARDS=1 TOKCE_EVERY=18 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20r32_96ep 32 32
    step bash night1210/eval_adapter.sh out_al_n20r32_96ep.gguf night1210/dose20.txt n20r32_96ep 20 --ctx

    echo "== round9 end $(date) =="
} > "$LOG" 2>&1
