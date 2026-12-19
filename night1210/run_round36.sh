#!/bin/bash
# Round 36 (2026-12-18): the decisive guard-off run on the fixed engine.
#   36 = 35a recipe (no wd, beta2 0.95, 132 targets, decay2, 10 ep) with ONLY GUARDS=0.
# 4090D A2 comparison caveat: local has no global grad-norm clip, so this is
#   "no guards + no global clip" vs "no guards + clip 1.0".
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LOG=night1210/round36.log
SENT=night1210/.keepawake_round36
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round36 start $(date) HEAD=$(git rev-parse --short HEAD) =="
    step env GUARDS=0 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        TARGETS="attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_" \
        GGML_OPT_ADAMW_BETA2=0.95 \
        EXTRA="-lr-min 2e-6 -decay-epochs 2" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_b2_ng 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2_ng.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_b2_ng_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2_ng.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_b2_ng_train100 100
    echo "== round36 end $(date) =="
} > "$LOG" 2>&1
