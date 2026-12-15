#!/bin/bash
# Round 24 (2026-12-15 night): after Round 23 ends, rebuild with the Bug 1 + Bug 5 fixes
# (default path stays bit-identical), verify, then re-test the two "void" masking results and
# run the two clean follow-ups.
#
#  Fixes applied to source (see night1210/_patch_bugfix_1215.py):
#    Bug 1: CE backward grad = softmax*row_w - label  (was softmax - label).  With a one-hot row
#           row_w == 1.0, so the default path is bit-identical (verified by the 1-epoch regression).
#           With w=0 / masked rows the old code produced a +softmax gradient (a bug).
#    Bug 5: LLAMA_TRAIN_LORA_SEED=0 no longer locks xorshift32 to all zeros.
#    Bug 3 (revert restarts AdamW bias correction) is NOT applied yet - it would change every long
#           run that has reverts, so it needs a re-baseline and a decision first.
#
#  Steps:
#   0. ninja rebuild build-vk + build-cpu  -> 1-epoch regression must print 1.86282
#   1. n20memft_fix_96ep  : MemFT hard mask re-test after the Bug 1 fix (same phase-1 adapter,
#                           same weight table as the old 0/20 arm; control was 11/20)
#   2. a2mask_fix_8ep     : answer-only mask re-test after the Bug 1 fix (old result 5.68 vs 4.74)
#   3. n50r64rs_384ep     : rsLoRA scaling r=64 alpha=45 DW_MAX=4.55, 384 ep (vs r=8 41/50, old
#                           r=64 alpha=128 10/50 at 192 ep)
#   4. n100uniq_s1_384ep  : seed=1 repeat of the 97/100 zero-shared-key run (stability)
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round24.log
SENT=night1210/.keepawake_round24
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round24 start $(date) =="

    echo "== waiting for round23 end =="
    until grep -qa "== round23 end" night1210/round23.log 2>/dev/null; do sleep 40; done
    sleep 8
    echo "round23 done at $(date +%H:%M:%S); rebuilding"
    cd /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
    step ninja -C build-vk llama-finetune
    step ninja -C build-cpu llama-finetune
    cd /c/MyData/Development/ZCode/gdn-backward-spike

    echo "== regression: default path must still be 1.86282 =="
    env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/dose20.txt 1 2e-5 regfix_1ep 32 2>&1 | grep -a "epoch-end"
    rm -f out_al_regfix_1ep.gguf

    # 1. MemFT hard mask re-test after the Bug 1 fix
    step env GUARDS=1 TOKCE=0 LLAMA_TRAIN_INIT_LORA=out_al_n20tail2_160ep.gguf \
        LLAMA_TRAIN_TOKEN_WT=night1210/wt_memft_n20.bin EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20memft_fix_96ep 32
    step bash night1210/eval_adapter.sh out_al_n20memft_fix_96ep.gguf night1210/dose20.txt n20memft_fix_96ep 20 --ctx

    # 2. answer-only mask re-test after the Bug 1 fix
    step env MASK=1 GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-5 a2mask_fix_8ep 32
    step bash night1210/eval_adapter.sh out_al_a2mask_fix_8ep.gguf night1210/digit16.txt a2mask_fix_8ep 100 --ctx

    # 3. rsLoRA scaling rank 64 (alpha=45, DW cap scaled to keep ||dW||_F <= 3.2)
    step env GUARDS=1 TOKCE=0 DW_MAX=4.55 EXTRA="$SCHED --lora-alpha 45" \
        bash night1210/run_aligned.sh night1210/dose50.txt 384 2e-5 n50r64rs_384ep 32 64
    step bash night1210/eval_adapter.sh out_al_n50r64rs_384ep.gguf night1210/dose50.txt n50r64rs_384ep 50 --ctx

    # 4. seed=1 repeat of the 97/100 zero-shared-key run
    step env LLAMA_TRAIN_LORA_SEED=1 GUARDS=1 TOKCE=0 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/digit16_uniq.txt 384 2e-5 n100uniq_s1_384ep 32
    step bash night1210/eval_adapter.sh out_al_n100uniq_s1_384ep.gguf night1210/digit16_uniq.txt n100uniq_s1_384ep 100 --ctx

    echo "== round24 end $(date) =="
} > "$LOG" 2>&1
