#!/bin/bash
# Round 4c: the learning-rate schedule, then the controls it needs. Ordered by priority; the chain
# can be cut after any step.
#
#  What rounds 3-4b established (all without guards unless stated):
#    lr 1e-4, batch 2  (c = 32):  loss minimum at step ~51, collapse by step ~80-130, NaN later
#    lr 1e-4, batch 16 (c = 256): loss minimum at step ~30 (0.477 nats/token), collapse by ~step 130
#    every target set breaks (all / SAFE without gating projections + conv1d); conv1d's LoRA tensors
#    are never in the graph (lora_b stays exactly 0), so no single weight kind is responsible
#    n = 2 at lr 1e-4: the index -> answer binding IS correct at steps 52-78, then destroyed
#  A bigger batch lowers the minimum but does not stop the rise: the constant step size is the
#  problem. The finetune tool has a per-epoch exponential schedule (-lr-min, -decay-epochs); with
#  10-step epochs (c = 256) it is fine-grained enough to cut the lr as soon as the minimum is near.
#
#  SCHED   lr 1e-4 -> 1e-5 over 3 epochs (30 steps), then 1e-5; c = 256, 16 epochs = 160 steps
#            n2sched_16ep    n = 2    (the binding that appeared at steps 52-78 and was lost)
#            b16sched_16ep   n = 100
#
#  DOSE    batch 2, 776 steps, no guards: lr 1e-5 (a2 without its guards) and 2e-5, the two points
#            between "stable but learns nothing" (1e-5 with guards) and "collapses" (1e-4).
#            a2ng_8ep, lr2e5ng_8ep
#
#  A.  finite-difference gradient audit (both backends)
#  C.  copy control (n = 100, c = 32, lr 1e-5, guards) + the evaluations lost earlier.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LL=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
SCHED="-lr-min 1e-5 -decay-epochs 3"

LOG=night1210/round4c.log
SENT=night1210/.keepawake_round4c
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

D16=night1210/digit16.txt
N2=night1210/ladder_n2.txt

{
    echo "== round4c start $(date) =="
    # ---- SCHED ----
    step env GUARDS=0 TOKCE_EVERY=13 EXTRA="$SCHED" bash night1210/run_aligned.sh $N2 16 1e-4 n2sched_16ep 256
    step bash night1210/eval_adapter.sh out_al_n2sched_16ep.gguf $N2 n2sched_16ep 12 --ctx
    step env GUARDS=0 TOKCE_EVERY=13 EXTRA="$SCHED" bash night1210/run_aligned.sh $D16 16 1e-4 b16sched_16ep 256
    step bash night1210/eval_adapter.sh out_al_b16sched_16ep.gguf $D16 b16sched_16ep 100 --ctx

    # ---- DOSE: batch 2, 776 steps, no guards ----
    step env GUARDS=0 TOKCE_EVERY=98 bash night1210/run_aligned.sh $D16 8 1e-5 a2ng_8ep
    step bash night1210/eval_adapter.sh out_al_a2ng_8ep.gguf $D16 a2ng_8ep 40
    step env GUARDS=0 TOKCE_EVERY=26 bash night1210/run_aligned.sh $D16 8 2e-5 lr2e5ng_8ep
    step bash night1210/eval_adapter.sh out_al_lr2e5ng_8ep.gguf $D16 lr2e5ng_8ep 40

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
    echo "== round4c end $(date) =="
} > "$LOG" 2>&1
