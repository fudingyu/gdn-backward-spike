#!/bin/bash
# Round 13 (2026-12-13 evening): rank 64 failed, and the guard counters say why.
#
#  r=8 at n=50 : exact 9/50, loss 1.508 -> 0.315, B_RENORM 23539 events, REVERT 3
#  r=64        : exact 2/50, loss 1.027 -> 0.459, B_RENORM     0 events, DW_RENORM 13354, REVERT 18
#  r=128       : exact 0/50, loss 0.926 -> 0.548, B_RENORM     0 events, DW_RENORM 25670, REVERT 31
#
#  So with higher rank the binding guard switches from the per-element b cap to the update-norm cap
#  (DW_RENORM), which now fires ~100-270x per epoch and is followed by 6-10x more trust-region
#  reverts (each reverts to the last good snapshot and zeroes m/v). The rank run is therefore not a
#  clean capacity test: it spends much of its budget being attenuated/rolled back.
#
#  Two ways to restore a comparable regime, both at n=50, 96 ep, TOKCE off (pure training):
#    A. r=64, DW cap scaled with sqrt(rank): 1.6 * sqrt(8) = 4.5
#    B. r=64, DW cap unchanged, lr scaled down by sqrt(8): 2e-5 / 2.83 = 7e-6
#
#  Pre-registered: if either arm returns to the r=8 regime (REVERT < 6, exact >= 9/50) then rank 64
#  is not intrinsically worse and the earlier "more rank is worse" was a guard artefact.
#  If both stay low, the guard story is not the whole story and rank 64+ really is worse here.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round13.log
SENT=night1210/.keepawake_round13
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round13 start $(date) =="

    step env GUARDS=1 TOKCE=0 DW_MAX=4.5 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose50.txt 96 2e-5 n50r64dw45_96ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64dw45_96ep.gguf night1210/dose50.txt n50r64dw45_96ep 50 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="-lr-min 2e-6 -decay-epochs 16" \
        bash night1210/run_aligned.sh night1210/dose50.txt 96 7e-6 n50r64lr7e6_96ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64lr7e6_96ep.gguf night1210/dose50.txt n50r64lr7e6_96ep 50 --ctx

    echo "== round13 end $(date) =="
} > "$LOG" 2>&1
