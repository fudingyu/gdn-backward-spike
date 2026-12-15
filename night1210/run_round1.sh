#!/bin/bash
# Round 1: measure the evaluation-condition gap on the existing adapter, then test whether
# record-aligned training (run_aligned.sh) closes it.
#
#   packed_ps : the existing digit_ps adapter (packed c=256 recipe, 8 ep) on its own corpus
#   base      : no adapter, on the aligned corpus
#   a1        : aligned c=32, 1 epoch = 97 steps, lr 1e-5
#   a2        : aligned c=32, 8 epochs = 776 steps, lr 1e-5
# Every evaluation reports both conditions: single record (deployment) and one record before it.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike

LOG=night1210/round1.log
SENT=night1210/.keepawake_round1
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round1 start $(date) =="
    step bash night1210/eval_adapter.sh out_n1210_digit_ps.gguf night1210/memo100_digit.txt packed_ps 100 --ctx
    step bash night1210/eval_adapter.sh "" night1210/digit16.txt base 100 --ctx
    step bash night1210/eval_adapter.sh out_al_a1.gguf night1210/digit16.txt a1 100 --ctx
    step bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-5 a2
    step bash night1210/eval_adapter.sh out_al_a2.gguf night1210/digit16.txt a2 100 --ctx
    echo "== round1 end $(date) =="
} > "$LOG" 2>&1
