#!/bin/bash
# Round 2: (a) redo the three evaluations round 1 lost to a script bug, (b) the lr axis on the
# aligned recipe. Same corpus (100-record digit mapping), same 97 steps, only lr / guards /
# targets change:
#   lr1e4_1ep     lr 1e-4, all targets, standard guards      -> reaches the guards' gain ball in ~1/10
#                                                                 of a2's steps
#   lr1e4ng_1ep   lr 1e-4, all targets, NO renorm/revert     -> is short-sequence training stable
#                                                                 past the old packed-sequence cliff?
#   safe1e4ng_1ep lr 1e-4, gating-free targets, NO guards    -> is the cliff carried by the GDN
#                                                                 gating projections (ssm_alpha/beta,
#                                                                 attn_gate, ssm_conv1d)?
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike

LOG=night1210/round2.log
SENT=night1210/.keepawake_round2
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }
SAFE=ffn_,attn_q,attn_k,attn_v,attn_output,ssm_out

{
    echo "== round2 start $(date) =="
    # wait for the a2 training that round 1 left behind (the chain was stopped, the trainer was not)
    for _ in $(seq 1 120); do
        busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
        if [ "${busy:-1}" = "0" ] && [ -f out_al_a2.gguf ]; then
            break
        fi
        sleep 10
    done
    echo "a2 wait done ($(date +%H:%M:%S))"
    step bash night1210/eval_adapter.sh out_al_a2.gguf night1210/digit16.txt a2 100 --ctx
    step bash night1210/eval_adapter.sh out_n1210_digit_ps.gguf night1210/memo100_digit.txt packed_ps 100 --ctx
    step bash night1210/eval_adapter.sh "" night1210/digit16.txt base 100 --ctx
    step bash night1210/eval_adapter.sh out_al_a1.gguf night1210/digit16.txt a1 100 --ctx
    step bash night1210/run_aligned.sh night1210/digit16.txt 1 1e-4 lr1e4_1ep
    step bash night1210/eval_adapter.sh out_al_lr1e4_1ep.gguf night1210/digit16.txt lr1e4_1ep 100 --ctx
    step env GUARDS=0 bash night1210/run_aligned.sh night1210/digit16.txt 1 1e-4 lr1e4ng_1ep
    step bash night1210/eval_adapter.sh out_al_lr1e4ng_1ep.gguf night1210/digit16.txt lr1e4ng_1ep 100 --ctx
    step env GUARDS=0 TARGETS=$SAFE bash night1210/run_aligned.sh night1210/digit16.txt 1 1e-4 safe1e4ng_1ep
    step bash night1210/eval_adapter.sh out_al_safe1e4ng_1ep.gguf night1210/digit16.txt safe1e4ng_1ep 100 --ctx
    echo "== round2 end $(date) =="
} > "$LOG" 2>&1
