#!/bin/bash
# Round 23 (2026-12-14 night): error bars for the long runs.
#
# Every long-run number so far is a single deterministic run. At 160 ep the same recipe gave
# 6/7/9/3 of 20 across four initialisations, so a single long run cannot be read as "80%".
# This adds two more seeds at n=20 (480 ep, 45 min each) and one at n=50 (384 ep, 86 min),
# using LLAMA_TRAIN_LORA_SEED (default constant unchanged, so seed 0 = the existing run).
#
# Reference points (default seed): n20long_480ep 16/20 (80%), n50ep384_384ep 41/50 (82%).
# Pre-registered: if the three n=20 seeds span more than 10 items (e.g. 10..20), then "80%" must
# be reported as a range and the n=100 52/100 likewise; if they sit within 5 items, the long-run
# numbers are stable enough to compare methods with single runs.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round23.log
SENT=night1210/.keepawake_round23
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round23 start $(date) =="

    for S in 1 2; do
        step env LLAMA_TRAIN_LORA_SEED=$S GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
            bash night1210/run_aligned.sh night1210/dose20.txt 480 2e-5 n20long_s${S}_480ep 32
        step bash night1210/eval_adapter.sh out_al_n20long_s${S}_480ep.gguf night1210/dose20.txt n20long_s${S}_480ep 20 --ctx
    done

    step env LLAMA_TRAIN_LORA_SEED=1 GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose50.txt 384 2e-5 n50ep384_s1_384ep 32
    step bash night1210/eval_adapter.sh out_al_n50ep384_s1_384ep.gguf night1210/dose50.txt n50ep384_s1_384ep 50 --ctx

    echo "== round23 end $(date) =="
} > "$LOG" 2>&1
