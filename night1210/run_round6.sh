#!/bin/bash
# Round 6 (2026-12-13 01:xx, overnight): the chosen recipe change after the dose run.
#
#  Choice: guards always on + a long decay tail (lr 2e-5 -> 5e-6 over 8 epochs), instead of
#  -opt sgd.  Rationale: the training gradients are O(1e5) per element (measured), so an SGD
#  learning rate has to be guessed over many orders of magnitude; the schedule keeps AdamW's
#  semantics and only changes how fast the step size shrinks.  The observed symptom (the loss
#  oscillating on a plateau while the answer digits stay at ln10) is what a finer step targets.
#
#  Rungs (same recipe, different number of distinct records):
#    n20      20 distinct, 96 ep    (same corpus as the 128-ep dose run -> direct comparison)
#    n5x4      5 distinct x4 repeats, 96 ep, evaluated on the 5 distinct records
#    n100    100 distinct (digit16), 32 ep (97 steps/ep; lower per-record dose, marked)
#
#  Criterion on every rung: answer digit 2/3 CE below ln10 = 2.303 and trending down;
#  first digit ~0; exact > constant baseline; terminator ~0.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 5e-6 -decay-epochs 8"
LOG=night1210/round6.log
SENT=night1210/.keepawake_round6
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round6 start $(date) =="

    # ---- n = 20, same corpus as the dose run ----
    step env GUARDS=1 TOKCE_EVERY=18 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20tail_96ep 32
    step bash night1210/eval_adapter.sh out_al_n20tail_96ep.gguf night1210/dose20.txt n20tail_96ep 20 --ctx

    # ---- n = 5 (x4 repeats in the stream), evaluated on the 5 distinct records ----
    step env GUARDS=1 TOKCE_EVERY=18 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose5x4.txt 96 2e-5 n5tail_96ep 32
    step bash night1210/eval_adapter.sh out_al_n5tail_96ep.gguf night1210/dose5.txt n5tail_96ep 5 --ctx

    # ---- n = 100 ----
    step env GUARDS=1 TOKCE_EVERY=98 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16.txt 32 2e-5 n100tail_32ep 32
    step bash night1210/eval_adapter.sh out_al_n100tail_32ep.gguf night1210/digit16.txt n100tail_32ep 100 --ctx

    echo "== round6 end $(date) =="
} > "$LOG" 2>&1
