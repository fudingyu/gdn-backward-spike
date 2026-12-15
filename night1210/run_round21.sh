#!/bin/bash
# Round 21 (2026-12-14): two corpus-only fixes for the n=100 lookup, each matched to the existing
# 52/100 run (384 ep, 37248 steps, ~372 clean-start exposures per item).
#
#  A. digit16_fill    - an unrelated 16-token filler record after every item (+1 at the end), so
#     every item is the first record of some window and the last item is no longer context-only.
#     192 ep = 38416 steps ~= the same total steps as the baseline.
#     Predictions if the "training form != deployment form" story is right: more correct items,
#     the last item no longer always wrong, single-record NLL closer to the with-context NLL.
#
#  B. digit16_apart   - keys "题00..题99" (neighbours differ by 1) replaced by numbers drawn from
#     700-999 with pairwise distance >= 2. Same 3-digit-token key shape, same answers.
#     384 ep = the baseline's epochs. Prediction if crosstalk comes from key similarity: fewer
#     wrong answers that are another item's answer landing on a nearby key.
#
# Baseline for both: n100long_384ep -> 52/100, single NLL 2.009, with-context NLL 0.944,
# last item wrong, crosstalk 48/48 of the wrong ones.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round21.log
SENT=night1210/.keepawake_round21
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round21 start $(date) =="

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16_apart.txt 384 2e-5 n100apart_384ep 32
    step bash night1210/eval_adapter.sh out_al_n100apart_384ep.gguf night1210/digit16_apart.txt n100apart_384ep 100 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16_fill.txt 192 2e-5 n100fill_192ep 32
    step bash night1210/eval_adapter.sh out_al_n100fill_192ep.gguf night1210/digit16.txt n100fill_192ep 100 --ctx

    echo "== round21 end $(date) =="
} > "$LOG" 2>&1
