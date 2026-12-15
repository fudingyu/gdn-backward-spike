#!/bin/bash
# Round 25c (2026-12-15 13:1x): same plan as Round 25b but with the LLAMA_CTX_PAD fix.
#
# Why round25b failed: GGML_PAD(x, n) is a power-of-two rounding macro, so LLAMA_CTX_PAD=192
# gave GGML_PAD(192,192)=320 (not 192) -> n_ctx=320, n_batch=192 -> the opt_init assert
# n_ctx_train % n_batch == 0 failed.  With a power-of-two granularity (64 for 192, 128 for 384)
# GGML_PAD leaves the value unchanged: 192 is a multiple of 64, 384 is a multiple of 128.
#
#   0a. smoke prog100_al (L=96  ctx=192 RECLEN=96  CTX_PAD=64)
#   0b. smoke grid100_al (L=192 ctx=384 RECLEN=192 CTX_PAD=128)
#   1.  prog100_al 96 ep
#   2.  digit16_uniq200 192 ep
#   3.  grid100_al 48 ep
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round25c.log
SENT=night1210/.keepawake_round25c
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round25c start $(date) =="

    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 1 2e-5 prog100al_smoke 192
    rm -f out_al_prog100al_smoke.gguf
    step env GUARDS=1 TOKCE=0 RECLEN=192 CTX_PAD=128 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 1 2e-5 grid100al_smoke 384
    rm -f out_al_grid100al_smoke.gguf

    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 96 2e-5 prog100_al_96ep 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_96ep.gguf night1210/prog100_al.txt prog100_al_96ep 100 --ctx

    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/digit16_uniq200.txt 192 2e-5 n200uniq_192ep 32
    step bash night1210/eval_adapter.sh out_al_n200uniq_192ep.gguf night1210/digit16_uniq200.txt n200uniq_192ep 200 --ctx

    step env GUARDS=1 TOKCE=0 RECLEN=192 CTX_PAD=128 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/grid100_al.txt 48 2e-5 grid100_al_48ep 384
    step env NPRED=128 bash night1210/eval_adapter.sh out_al_grid100_al_48ep.gguf night1210/grid100_al.txt grid100_al_48ep 100

    echo "== round25c end $(date) =="
} > "$LOG" 2>&1
