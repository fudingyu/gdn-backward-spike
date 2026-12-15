#!/bin/bash
# Round 10 (2026-12-13 afternoon): the slot test, pre-registered.
#
#  What the review established:
#   - training is deterministic (fixed xorshift LoRA init 0x9E3779B9, default-seeded mt19937 shuffle),
#     so a rerun cannot give error bars and 6/2/7 for rank 8/16/32 are three deterministic draws;
#   - counts are stable across permutations (6/6/6/5 at n=20) but the identities move with the
#     corpus order, and position 0 / item 0 have no privilege.
#
#  Question: do the counts saturate (a small number of "slots") or keep growing with n?
#  Fixed recipe (guards, 2e-5 -> 2e-6 over 16 ep), 96 ep, c=32, natural order, only n changes:
#      n=20 -> 6/20 (already measured)   n=30 -> ?   n=40 -> ?   n=50 -> 9/50 (already measured)
#
#  Pre-registered: counts in 5..9 for both new rungs => slot reading; clearly above 9 (e.g. 12+ at
#  n=40) => capacity curve instead.  Report exact vs the constant baseline as always.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round10.log
SENT=night1210/.keepawake_round10
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round10 start $(date) =="

    step env GUARDS=1 TOKCE_EVERY=28 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose30.txt 96 2e-5 n30slot_96ep 32
    step bash night1210/eval_adapter.sh out_al_n30slot_96ep.gguf night1210/dose30.txt n30slot_96ep 30 --ctx

    step env GUARDS=1 TOKCE_EVERY=38 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose40.txt 96 2e-5 n40slot_96ep 32
    step bash night1210/eval_adapter.sh out_al_n40slot_96ep.gguf night1210/dose40.txt n40slot_96ep 40 --ctx

    echo "== round10 end $(date) =="
} > "$LOG" 2>&1
