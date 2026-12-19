#!/bin/bash
# Round 38 (2026-12-19): guard-off + in-graph global L2 gradient norm clipping (max_norm=1.0)
#   WITH ggml.c bwd_grad_scale_down=1.0 fix (eliminated 1/4096 FP16 underflow in backward matmuls;
#   all 24 layers CPU-vs-Vulkan grad cos now >= 0.999990, blk.0 0.548 -> 0.999993).
# Direct 1:1 alignment with 4090D A2-bs1-lr2e5-r8 ("no guards + clip 1.0").
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LOG=night1210/round38.log
SENT=night1210/.keepawake_round38
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round38 start $(date) HEAD=$(git rev-parse --short HEAD) =="
    step env GUARDS=0 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        TARGETS="attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_" \
        GGML_OPT_ADAMW_BETA2=0.95 \
        GGML_OPT_GRAD_CLIP_NORM=1.0 \
        EXTRA="-lr-min 2e-6 -decay-epochs 2" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_b2_ng_clip1_r38 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2_ng_clip1_r38.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_b2_ng_clip1_r38_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_b2_ng_clip1_r38.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_b2_ng_clip1_r38_train100 100
    echo "== round38 end $(date) =="
} > "$LOG" 2>&1
