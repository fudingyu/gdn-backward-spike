#!/bin/bash
# Round 34 (2026-12-18): local default LoRA attaches 204 targets, 4090D inject_lora attaches 132.
# The extra 72 = ssm_alpha (in_proj_a) + ssm_beta (in_proj_b) = 36 GDN gate projections
# + ssm_out (out_proj) 18 + ssm_conv1d (dead) 18. 4090D's 132 = 18*(in_proj_qkv, in_proj_z)
# + 6*(q,k,v,o) + 24*(gate,up,down).
#   34a: 30a with ONLY the TARGETS switched to the 4090D-matching 132 modules   (~2.5 h)
#   34b: 34a with GUARDS=0 (does it stay stable like 4090D A2?)                  (~2.5 h)
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 2"
TGT="attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_"
LOG=night1210/round34.log
SENT=night1210/.keepawake_round34
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round34 start $(date) HEAD=$(git rev-parse --short HEAD) =="

    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 TARGETS="$TGT" \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_train100 100

    step env GUARDS=0 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 TARGETS="$TGT" \
        EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_ng 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_ng.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_ng_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_ng.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_ng_train100 100

    echo "== round34 end $(date) =="
} > "$LOG" 2>&1
