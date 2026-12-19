#!/bin/bash
# Round 35b only: 34a + weight decay 0.01 (the 35a part already finished; this arm failed to
# launch at 20:13 because '-wd 0.01' sat in env's argument list).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LOG=night1210/round35b.log
step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }
{
    echo "== round35b start $(date) HEAD=$(git rev-parse --short HEAD) =="
    step env GUARDS=1 TOKCE=0 MASK=1 RECLEN=96 CTX_PAD=64 \
        TARGETS="attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_" \
        GGML_OPT_REVERT_RESET_T=1 GGML_OPT_REVERT_ABS_TOL=0.002 \
        EXTRA="-lr-min 2e-6 -decay-epochs 2 -wd 0.01" \
        bash night1210/run_aligned.sh night1210/prog1000_sl_al.txt 10 2e-5 \
        prog1000_sl_10ep_mask_prompt_tgt132_wd 192
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_wd.gguf \
        night1210/prog100_unseen_sl.txt prog1000_sl_10ep_tgt132_wd_unseen_sl 100
    step bash night1210/eval_adapter.sh out_al_prog1000_sl_10ep_mask_prompt_tgt132_wd.gguf \
        night1210/prog1000_sl_al.txt prog1000_sl_10ep_tgt132_wd_train100 100
    echo "== round35b end $(date) =="
} > "$LOG" 2>&1
