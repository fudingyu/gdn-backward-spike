#!/bin/bash
# Round 5 (2026-12-12 afternoon): handoff §4.2 (schedule at a deployment-like batch) then §4.4
# (copy control) and the three evaluations that were lost.
#
#  SCHED128: same per-epoch exponential decay that stopped the cliff at c=256, but at c=128
#  (8 records/step, clean start = 1/8 of each sample, 22 steps/epoch -> decay granularity still
#  fine). Criterion: single-record answer digits 2/3 below ln10 = 2.303, first digit / terminator
#  back to ~0.00, exact > constant baseline.
#
#  COPY100: 题47 -> 047 instead of a lookup table; same tokens, same length. If copying is also
#  unlearnable the "surface -> answer" path cannot be built at this gain; if copying IS learned
#  the difference is "new circuit vs bending an existing one".
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 1e-5 -decay-epochs 3"
LOG=night1210/round5.log
SENT=night1210/.keepawake_round5
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

D16=night1210/digit16.txt
N2=night1210/ladder_n2.txt
CP=night1210/copy100.txt

{
    echo "== round5 start $(date) =="

    # ---- §4.2  schedule at c = 128 ----
    step env GUARDS=0 TOKCE_EVERY=11 EXTRA="$SCHED" bash night1210/run_aligned.sh $D16 32 1e-4 sched128_32ep 128
    step bash night1210/eval_adapter.sh out_al_sched128_32ep.gguf $D16 sched128_32ep 100 --ctx

    step env GUARDS=0 TOKCE_EVERY=11 EXTRA="$SCHED" bash night1210/run_aligned.sh $N2 32 1e-4 n2sched128_32ep 128
    step bash night1210/eval_adapter.sh out_al_n2sched128_32ep.gguf $N2 n2sched128_32ep 100 --ctx

    # ---- §4.4  copy control ----
    step bash night1210/run_aligned.sh $CP 8 1e-5 copy100_lr1e5_8ep
    step bash night1210/eval_adapter.sh out_al_copy100_lr1e5_8ep.gguf $CP copy100_lr1e5_8ep 100 --ctx

    # ---- §4.3  evaluations lost earlier ----
    step bash night1210/probe_ntok_run.sh
    step bash night1210/eval_adapter.sh out_al_a2mask_8ep.gguf $D16 a2mask_8ep 100 --ctx
    step bash night1210/eval_adapter.sh "" $D16 base 100 --ctx

    echo "== round5 end $(date) =="
} > "$LOG" 2>&1
