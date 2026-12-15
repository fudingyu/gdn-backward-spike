#!/bin/bash
# Round 25b (2026-12-15): real-task aligned corpora (Gemini priority #1) + n=200 capacity (#3).
# Waits for round25a end (dose-response) then runs, strictly serialized:
#   0a. 1-epoch smoke/time probe: prog100_al (L=96, ctx=192, RECLEN=96)
#   0b. 1-epoch smoke/time probe: grid100_al (L=192, ctx=384, RECLEN=192)
#   1.  prog100_al 96 ep  -> eval_sng --ctx (n-predict 32)
#   2.  digit16_uniq200 192 ep -> eval_sng --ctx (n=200)
#   3.  grid100_al 48 ep -> eval_sng (no --ctx; n-predict 128)
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round25b.log
SENT=night1210/.keepawake_round25b
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round25b start $(date) =="
    until grep -qa "== round25a end" night1210/round25a.log 2>/dev/null; do sleep 30; done
    sleep 5
    echo "round25a done at $(date +%H:%M:%S)"

    # smoke probes (also give the per-epoch wall clock for the two padded contexts)
    step env GUARDS=1 TOKCE=0 RECLEN=96 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 1 2e-5 prog100al_smoke 192
    rm -f out_al_prog100al_smoke.gguf
    step env GUARDS=1 TOKCE=0 RECLEN=192 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 1 2e-5 grid100al_smoke 384
    rm -f out_al_grid100al_smoke.gguf

    # 1. real task: prog100 (aligned padded)
    step env GUARDS=1 TOKCE=0 RECLEN=96 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 96 2e-5 prog100_al_96ep 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_96ep.gguf night1210/prog100_al.txt prog100_al_96ep 100 --ctx

    # 2. n=200 unique-key capacity
    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/digit16_uniq200.txt 192 2e-5 n200uniq_192ep 32
    step bash night1210/eval_adapter.sh out_al_n200uniq_192ep.gguf night1210/digit16_uniq200.txt n200uniq_192ep 200 --ctx

    # 3. real task: grid100 (aligned padded)
    step env GUARDS=1 TOKCE=0 RECLEN=192 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 48 2e-5 grid100_al_48ep 384
    step env NPRED=128 bash night1210/eval_adapter.sh out_al_grid100_al_48ep.gguf night1210/grid100_al.txt grid100_al_48ep 100

    echo "== round25b end $(date) =="
} > "$LOG" 2>&1
