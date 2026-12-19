#!/bin/bash
# Round 35 (2026-12-18): remaining engine-side differences after 34 (gates removed = 36/39,
# guards off = diverges). 4090D A2 recipe vs local, next candidates in order:
#   35a: + AdamW beta2 0.999 -> 0.95 (4090D uses 0.95; short v-memory helps bs=1 gradient noise)
#   35b: + weight decay 0 -> 0.01 (4090D uses 0.01)
# Both keep: TARGETS=132-module set, -decay-epochs 2, guards on, everything else = 30a.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 2"
TGT="attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_"
LOG=night1210/round35.log
SENT=night1210/.keepawake_round35
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round35 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 TARGETS="$TGT" \
        GGML_OPT_ADAMW_BETA2=0.95 \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_b2 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_b2_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_b2_train100 100

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 TARGETS="$TGT" \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED -wd 0.01" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_wd 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_wd.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_wd_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_wd.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_wd_train100 100

    echo "== round35 end $(date) =="
} > "$LOG" 2>&1
