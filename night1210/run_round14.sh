#!/bin/bash
# Round 14 (2026-12-13 evening): is the trust-region revert the ONLY thing holding r=64 back?
#
#  Evidence so far at n=50, 96 ep:
#    r=8   exact 9/50, REVERT  3
#    r=64  exact 2/50, REVERT 18   (DW cap 1.6, lr 2e-5)
#    r=64  exact 1/50, REVERT 32   (DW cap 4.5 -> cap stops binding, reverts rise)
#    r=64  exact 1/50, REVERT 32   (lr 7e-6 -> fewer renorms, reverts stay)
#  Both fixes left the revert count HIGHER than the un-touched r=64 run, so the two knobs we tried
#  are not what drives it. This arm loosens the trust region itself: REVERT_TOL 0.10 -> 0.30
#  (the EMA may rise 30% above the best before three checks trigger a restore), everything else at
#  the r=8 defaults.
#
#  Pre-registered: REVERT < 6 AND exact >= 9/50 => the revert was the only constraint, rank 64 is
#  viable and worth pushing; REVERT drops but exact stays <= 2/50 => the r=64 deficit is not the
#  reverts, and the rank branch closes for good on this machine.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round14.log
SENT=night1210/.keepawake_round14
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round14 start $(date) =="
    step env GUARDS=1 TOKCE=0 RTOL=0.30 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose50.txt 96 2e-5 n50r64rt30_96ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64rt30_96ep.gguf night1210/dose50.txt n50r64rt30_96ep 50 --ctx
    echo "== round14 end $(date) =="
} > "$LOG" 2>&1
