#!/bin/bash
# Round 3. Aligned training closed the evaluation gap (a2: single 4.74 vs in-context 4.76
# nats/record) but the answer digits sit exactly at ln(10) = uniform guessing, and lr 1e-4 rises
# after its minimum at step ~52 (the same gain cliff the packed recipe had, so it does not come
# from sequence packing). This round asks what moves the mapping. Steps are ordered by priority:
#
#   base_nt        base model, thinking-disabled assistant prefix  -> is the base's clean-start
#                                                                  penalty the missing <think> block?
#   probe_ntok     regenerate the forced-token breakdown used by the report
#   n2_lr1e5_8ep   capacity ladder n=2 at the a2 recipe: does even a 2-record mapping get learned?
#   a2mask_8ep     a2 recipe + answer-only loss: the record index is unpredictable by content,
#                  its gradient is noise for the mapping
#   lr1e4ng_8ep    lr 1e-4, 8 ep, NO guards, dense per-token dump: which token roles rise at the cliff?
#   packed_ps/base the two evaluations round 2 lost to the lingering-server race
#   n10 / lr1e4_8ep / lr1e4mask_8ep: the rest of the ladder and the lr x mask crossing
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"

LOG=night1210/round3.log
SENT=night1210/.keepawake_round3
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round3 start $(date) =="
    step ninja -C /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk llama-finetune
    step env THINK=1 bash night1210/eval_adapter.sh "" night1210/digit16.txt base_nt 100 --ctx
    step bash night1210/probe_ntok_run.sh
    step bash night1210/run_aligned.sh night1210/ladder_n2.txt 8 1e-5 n2_lr1e5_8ep
    step bash night1210/eval_adapter.sh out_al_n2_lr1e5_8ep.gguf night1210/ladder_n2.txt n2_lr1e5_8ep 12 --ctx
    step env MASK=1 bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-5 a2mask_8ep
    step bash night1210/eval_adapter.sh out_al_a2mask_8ep.gguf night1210/digit16.txt a2mask_8ep 100 --ctx
    step env GUARDS=0 TOKCE_EVERY=26 bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-4 lr1e4ng_8ep
    step bash night1210/eval_adapter.sh out_al_lr1e4ng_8ep.gguf night1210/digit16.txt lr1e4ng_8ep 100 --ctx
    step bash night1210/eval_adapter.sh out_n1210_digit_ps.gguf night1210/memo100_digit.txt packed_ps 100 --ctx
    step bash night1210/eval_adapter.sh "" night1210/digit16.txt base 100 --ctx
    step bash night1210/run_aligned.sh night1210/ladder_n10.txt 8 1e-5 n10_lr1e5_8ep
    step bash night1210/eval_adapter.sh out_al_n10_lr1e5_8ep.gguf night1210/ladder_n10.txt n10_lr1e5_8ep 20 --ctx
    step bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-4 lr1e4_8ep
    step bash night1210/eval_adapter.sh out_al_lr1e4_8ep.gguf night1210/digit16.txt lr1e4_8ep 100 --ctx
    step env MASK=1 bash night1210/run_aligned.sh night1210/digit16.txt 8 1e-4 lr1e4mask_8ep
    step bash night1210/eval_adapter.sh out_al_lr1e4mask_8ep.gguf night1210/digit16.txt lr1e4mask_8ep 100 --ctx
    # the two 1-epoch no-guard runs round 2 lost to an empty-array bug in run_aligned.sh
    step env GUARDS=0 bash night1210/run_aligned.sh night1210/digit16.txt 1 1e-4 lr1e4ng_1ep
    step bash night1210/eval_adapter.sh out_al_lr1e4ng_1ep.gguf night1210/digit16.txt lr1e4ng_1ep 100
    step env GUARDS=0 TARGETS=ffn_,attn_q,attn_k,attn_v,attn_output,ssm_out bash night1210/run_aligned.sh night1210/digit16.txt 1 1e-4 safe1e4ng_1ep
    step bash night1210/eval_adapter.sh out_al_safe1e4ng_1ep.gguf night1210/digit16.txt safe1e4ng_1ep 100
    echo "== round3 end $(date) =="
} > "$LOG" 2>&1
