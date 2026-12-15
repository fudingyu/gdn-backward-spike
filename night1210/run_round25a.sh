#!/bin/bash
# Round 25a (2026-12-15 morning): n100 zero-shared-key dose-response (Gemini priority #2).
# Compares 128 ep and 192 ep with the existing 384 ep result (97/100, seed default).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round25a.log
SENT=night1210/.keepawake_round25a
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round25a start $(date) =="

    for E in 128 192; do
        step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
            bash night1210/run_aligned.sh night1210/digit16_uniq.txt "$E" 2e-5 n100uniq_${E}ep 32
        step bash night1210/eval_adapter.sh out_al_n100uniq_${E}ep.gguf night1210/digit16_uniq.txt n100uniq_${E}ep 100 --ctx
    done

    echo "== round25a end $(date) =="
} > "$LOG" 2>&1
