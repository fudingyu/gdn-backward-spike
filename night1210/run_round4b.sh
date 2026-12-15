#!/bin/bash
# Round 4b: the rest of round 4 after the build fix, re-ordered by what the first D block showed.
# Steps are ordered by priority; the chain can be cut after any step.
#
#  D (done, c = 32): lr 1e-4 x 194 steps without guards destroys the forward with EVERY target set
#     (all: 18.2 nats/record, terminator 26.6; SAFE: 9.9 / 5.1). So no single weight kind is the
#     culprit - removing the gating projections and the conv taps only softens it.
#
#  BATCH.  Every optimizer step sees ONE sequence = 2 records (32 tokens). AdamW moves every
#     parameter ~lr per step; parameters whose gradient sign is consistent accumulate signal
#     (~ lr x steps), the rest random-walk (~ lr x sqrt(steps)). With 2 records per step most
#     gradient signs flip from step to step, so a higher lr mostly buys noise - which is what the
#     collapse looks like. The aligned corpora need no tool change to test this: c = 256 makes one
#     sample [ record i (clean start) | records i+1 .. i+15 (with context) ] = a 16-record batch.
#       b16_lr1e4ng_16ep   n = 100, c = 256, lr 1e-4, 160 steps (same 16 epochs as SLOW)
#       n2b16_lr1e4ng_16ep n = 2,   c = 256, lr 1e-4, 160 steps
#     then, only if the first one stayed stable (final loss < 2.0), lr 3e-4 with the same batch:
#       b16_lr3e4ng_8ep / n2b16_lr3e4ng_8ep (80 steps)
#
#  D'  the two single-exclusion sets at c = 32 (which of conv1d / gating projections matters more)
#
#  SLOW  same gain reached slowly, c = 32: lr 2e-5 x 1843 steps (|lora_b| ~ 0.035) versus
#     lr 1e-4 x 194 steps (~ 0.037): noise ~ lr x sqrt(steps) is 1.6x lower at the same gain.
#
#  A.  finite-difference gradient audit (both backends; needs the rebuilt binaries)
#
#  C.  copy control (n = 100, c = 32, lr 1e-5, guards) + the evaluations lost earlier.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LL=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
SAFE=ffn_,attn_q,attn_k,attn_v,attn_output,ssm_out
NOCONV=$SAFE,ssm_alpha,ssm_beta,attn_gate
NOGATE=$SAFE,ssm_conv1d

LOG=night1210/round4b.log
SENT=night1210/.keepawake_round4b
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

# the round-4 shell was stopped while its first n = 2 training ran on as an orphan: wait for it
for _ in $(seq 1 150); do
    busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
    [ "${busy:-1}" = "0" ] && break
    sleep 5
done

# final running-mean loss of an aligned run, "nan" when missing
final_loss() {
    tr '\r' '\n' < "night1210/al_$1.log" | grep -oE "data=0*[0-9]+/0*[0-9]+ loss=[-0-9.naN]+" | tail -1 | sed 's/.*loss=//'
}
stable() {   # 1 when the run's final loss is a number below 2.0
    python -I -c "import sys
try:
    print(1 if float(sys.argv[1]) < 2.0 else 0)
except Exception:
    print(0)" "$(final_loss "$1")"
}

D16=night1210/digit16.txt
N2=night1210/ladder_n2.txt

{
    echo "== round4b start $(date) =="
    step ninja -C "$LL/build-vk" llama-finetune
    step bash night1210/eval_adapter.sh out_al_n2_lr1e4ng_8ep.gguf $N2 n2_lr1e4ng_8ep 12 --ctx

    # ---- BATCH: 16 records per step ----
    step env GUARDS=0 TOKCE_EVERY=13 bash night1210/run_aligned.sh $D16 16 1e-4 b16_lr1e4ng_16ep 256
    step bash night1210/eval_adapter.sh out_al_b16_lr1e4ng_16ep.gguf $D16 b16_lr1e4ng_16ep 100 --ctx
    step env GUARDS=0 TOKCE_EVERY=13 bash night1210/run_aligned.sh $N2 16 1e-4 n2b16_lr1e4ng_16ep 256
    step bash night1210/eval_adapter.sh out_al_n2b16_lr1e4ng_16ep.gguf $N2 n2b16_lr1e4ng_16ep 12 --ctx
    if [ "$(stable b16_lr1e4ng_16ep)" = "1" ]; then
        echo "== b16_lr1e4ng_16ep stayed stable (final loss $(final_loss b16_lr1e4ng_16ep)): scaling lr with the batch ($(date +%H:%M:%S))"
        step env GUARDS=0 TOKCE_EVERY=10 bash night1210/run_aligned.sh $D16 8 3e-4 b16_lr3e4ng_8ep 256
        step bash night1210/eval_adapter.sh out_al_b16_lr3e4ng_8ep.gguf $D16 b16_lr3e4ng_8ep 40
        step env GUARDS=0 TOKCE_EVERY=10 bash night1210/run_aligned.sh $N2 8 3e-4 n2b16_lr3e4ng_8ep 256
        step bash night1210/eval_adapter.sh out_al_n2b16_lr3e4ng_8ep.gguf $N2 n2b16_lr3e4ng_8ep 12 --ctx
    else
        echo "== b16_lr1e4ng_16ep did not stay stable (final loss $(final_loss b16_lr1e4ng_16ep)): lr 3e-4 arm skipped ($(date +%H:%M:%S))"
    fi

    # ---- D': single exclusions at c = 32 ----
    step env GUARDS=0 TOKCE_EVERY=13 TARGETS=$NOCONV bash night1210/run_aligned.sh $D16 2 1e-4 noconv1e4ng_2ep
    step env GUARDS=0 TOKCE_EVERY=13 TARGETS=$NOGATE bash night1210/run_aligned.sh $D16 2 1e-4 nogate1e4ng_2ep
    step bash night1210/eval_adapter.sh out_al_noconv1e4ng_2ep.gguf $D16 noconv1e4ng_2ep 40
    step bash night1210/eval_adapter.sh out_al_nogate1e4ng_2ep.gguf $D16 nogate1e4ng_2ep 40

    # ---- SLOW: same gain as lr 1e-4 x 194 steps, reached in 9.5x more steps ----
    step env GUARDS=0 TOKCE_EVERY=103 bash night1210/run_aligned.sh $D16 19 2e-5 lr2e5ng_19ep
    step bash night1210/eval_adapter.sh out_al_lr2e5ng_19ep.gguf $D16 lr2e5ng_19ep 40

    # ---- A. finite-difference gradient audit ----
    step ninja -C "$LL/build-cpu" llama-finetune
    step python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend vk --groups 4
    step python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend cpu --groups 4

    # ---- C. copy control ----
    step bash night1210/run_aligned.sh night1210/copy100.txt 8 1e-5 copy100_lr1e5_8ep
    step bash night1210/eval_adapter.sh out_al_copy100_lr1e5_8ep.gguf night1210/copy100.txt copy100_lr1e5_8ep 100 --ctx

    # ---- evaluations lost earlier ----
    step bash night1210/probe_ntok_run.sh
    step bash night1210/eval_adapter.sh out_al_a2mask_8ep.gguf $D16 a2mask_8ep 100 --ctx
    step bash night1210/eval_adapter.sh "" $D16 base 100 --ctx
    step env GUARDS=0 TOKCE_EVERY=26 TARGETS=$SAFE bash night1210/run_aligned.sh $N2 8 1e-4 n2_safe1e4ng_8ep
    step bash night1210/eval_adapter.sh out_al_n2_safe1e4ng_8ep.gguf $N2 n2_safe1e4ng_8ep 12 --ctx
    echo "== round4b end $(date) =="
} > "$LOG" 2>&1
