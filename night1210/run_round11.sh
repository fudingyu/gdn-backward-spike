#!/bin/bash
# Round 11 (2026-12-13): error bars. Same exact recipe as n20tail2_160ep, only the LoRA init
# constant changes (new env LLAMA_TRAIN_LORA_SEED; default path verified bit-identical: a 1-epoch
# run reproduces 1.86282 == the recorded 1.863).
#
#  Baseline (default constant 0x9E3779B9): exact 6/20, items {0,2,6,9,10,11}.
#  Seeds 1/2/3 at the same recipe tell us whether "6/20" and the 4-9 count band are properties of
#  the recipe or of one lucky initialisation.
#
#  Pre-registered: counts {3..9} for all three => the band is a recipe property; a spread of, say,
#  2..10 => single-run numbers need an error bar everywhere they are quoted.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round11.log
SENT=night1210/.keepawake_round11
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round11 start $(date) =="

    for S in 1 2 3; do
        step env LLAMA_TRAIN_LORA_SEED=$S GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
            bash night1210/run_aligned.sh night1210/dose20.txt 160 2e-5 n20s${S}_160ep 32
        step bash night1210/eval_adapter.sh out_al_n20s${S}_160ep.gguf night1210/dose20.txt n20s${S}_160ep 20 --ctx
    done

    echo "== round11 end $(date) =="
} > "$LOG" 2>&1
