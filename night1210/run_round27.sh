#!/bin/bash
# Round 27 (2026-12-16 late morning): factor decomposition of the prog100_al_192ep_mask = 48/100 result.
#   Old cells: 96ep unmasked (reset_t off) = 4/100 ; 192ep masked + reset_t = 48/100.
#   1. prog100_al_96ep_mask_r3   : 96 ep, masked ('的' padding w=0), GGML_OPT_REVERT_RESET_T=1
#        -> vs the old 96ep unmasked cell: does masking alone (at 96 ep) lift it?
#   2. prog100_al_192ep_nomask_r3: 192 ep, NO mask (no wt_flat), GGML_OPT_REVERT_RESET_T=1
#        -> vs the 192ep masked cell: how much of the 48/100 is the mask vs length+reset?
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round27.log
SENT=night1210/.keepawake_round27
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round27 start $(date) =="

    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 \
        LLAMA_TRAIN_TOKEN_WT_FLAT=night1210/wt_flat_prog100_al.bin \
        GGML_OPT_REVERT_RESET_T=1 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 96 2e-5 prog100_al_96ep_mask_r3 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_96ep_mask_r3.gguf night1210/prog100_al.txt prog100_al_96ep_mask_r3 100 --ctx

    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 \
        GGML_OPT_REVERT_RESET_T=1 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 192 2e-5 prog100_al_192ep_nomask_r3 192
    step bash night1210/eval_adapter.sh out_al_prog100_al_192ep_nomask_r3.gguf night1210/prog100_al.txt prog100_al_192ep_nomask_r3 100 --ctx

    echo "== round27 end $(date) =="
} > "$LOG" 2>&1
