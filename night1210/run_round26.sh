#!/bin/bash
# Round 26 (2026-12-15 night, after Round 25c review):
#   1. n200uniq_384ep        : fresh 384 ep on digit16_uniq200.txt (same recipe as n=100 384ep -> 97/100)
#   2. prog100_al_192ep_mask : 192 ep, flat weight mask zeroes the '的' padding (24.8% of labels),
#                              GGML_OPT_REVERT_RESET_T=1 (Bug 3 env-gated fix) on.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round26.log
SENT=night1210/.keepawake_round26
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round26 start $(date) =="

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/digit16_uniq200.txt 384 2e-5 n200uniq_384ep 32
    step bash night1210/eval_adapter.sh out_al_n200uniq_384ep.gguf night1210/digit16_uniq200.txt n200uniq_384ep 200 --ctx

    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 \
        LLAMA_TRAIN_TOKEN_WT_FLAT=night1210/wt_flat_prog100_al.bin GGML_OPT_REVERT_RESET_T=1 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 192 2e-5 prog100_al_192ep_mask 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_192ep_mask.gguf night1210/prog100_al.txt prog100_al_192ep_mask 100 --ctx

    echo "== round26 end $(date) =="
} > "$LOG" 2>&1
