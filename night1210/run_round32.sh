#!/bin/bash
# Round 32 (2026-12-18): the last two suspects behind local 30a (29/100) vs the 4090D twin
# (A2: same r8 / lr 2e-5 / bs 1 / 10,000 steps, no guards -> 93/100).
#   32a: 30a with ALL guards off (GUARDS=0 keeps only grad sanitize + abs limit)          (~2.5 h)
#   32b: 30a with guards on but the B cap raised 7x (B_MAX 0.014 -> 0.10)               (~2.5 h)
# If 32a reaches ~80-93/100 the B cap is the cause; if 32a diverges, 32b is the relaxed version;
# if both stay near 30/100 the cause is the local data layout / engine, not the guards.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 2"
LOG=night1210/round32.log
SENT=night1210/.keepawake_round32
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round32 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    step env GUARDS=0 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_noguard 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_noguard.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_noguard_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_noguard.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_noguard_train100 100

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 B_MAX=0.10 \
        GGML_OPT_REVERT_RESET_T=1 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_bmax10 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_bmax10.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_bmax10_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_bmax10.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_bmax10_train100 100

    echo "== round32 end $(date) =="
} > "$LOG" 2>&1
