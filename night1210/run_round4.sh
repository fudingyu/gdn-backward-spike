#!/bin/bash
# Round 4: what breaks at the cliff, and is there a usable high-lr regime.
# Steps are ordered by priority; the chain can be cut after any step.
#
#  D. Which LoRA targets destroy the forward at high lr?  (2 epochs = 194 steps, lr 1e-4, NO guards)
#     Unguarded lr 1e-4 with every target: loss minimum at step ~51, then even the template tokens
#     blow up (28 nats on `<|im_start|>`/user/newlines at step 77) and epoch 8 ends in NaN.
#     Four target sets at the same lr / steps:
#       all      every target (13 weight kinds)                         = lr1e4ng_2ep
#       SAFE     ffn_*, attention q/k/v/output, ssm_out                = safe1e4ng_2ep
#       NOCONV   all except ssm_conv1d (LoRA on the 4 conv taps: lora_a init 1/sqrt(4) = 0.5,
#                16x that of every other target)                        = noconv1e4ng_2ep
#       NOGATE   all except the GDN gating projections (ssm_alpha, ssm_beta, attn_gate)
#                                                                     = nogate1e4ng_2ep
#
#  B. Does the simplest prompt->answer binding (n = 2) need more gain than the guards allow?
#     lr 1e-5 / 776 steps: "previous answer -> answer" learned (0.03 nats), "index -> answer" not.
#     lr 1e-4, NO guards, 8 epochs, all targets vs SAFE targets.
#
#  HIGH  n = 100 at lr 1e-4 with SAFE targets, 8 epochs: the candidate recipe.
#
#  A. Is the computed gradient the gradient?  (finite differences, both backends)
#     The only gradient check so far was CPU-vs-Vulkan; both run the same graph, so an error
#     shared by both is invisible to it. grad_audit.py perturbs layer groups of LoRA tensors
#     along their own backward gradient and measures the loss response: cos = 1 means exact.
#
#  SLOW  Same gain reached slowly: lr 2e-5 x 16 epochs (1552 steps, |lora_b| ~ 0.030) versus
#     lr 1e-4 x 2 epochs (194 steps, ~ 0.037). Stable here and not there = the step size breaks
#     it, not the gain, and "lower lr for longer" is the way past the guard ball.
#
#  C. Copy control (n = 100): the answer is the record's own index (题47 -> 047), same tokens and
#     length as digit16. If even copying the prompt is not learned, the prompt->answer pathway
#     cannot be built at this gain at all; if copying is learned and the permutation is not, the
#     difference is the cost of building a new circuit versus bending an existing one.
#
# plus: the probe and the evaluations lost to the lingering-server race / the terminator-text bug.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
LL=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
# --lora-targets is a comma-separated substring match ("attn_q" also covers "attn_qkv").
SAFE=ffn_,attn_q,attn_k,attn_v,attn_output,ssm_out
NOCONV=$SAFE,ssm_alpha,ssm_beta,attn_gate
NOGATE=$SAFE,ssm_conv1d

LOG=night1210/round4.log
SENT=night1210/.keepawake_round4
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }
D16=night1210/digit16.txt
N2=night1210/ladder_n2.txt

{
    echo "== round4 start $(date) =="
    step ninja -C "$LL/build-vk" llama-finetune

    # ---- D. the cliff, target by target (lr 1e-4, 194 steps, no guards) ----
    step env GUARDS=0 TOKCE_EVERY=13 bash night1210/run_aligned.sh $D16 2 1e-4 lr1e4ng_2ep
    step env GUARDS=0 TOKCE_EVERY=13 TARGETS=$SAFE bash night1210/run_aligned.sh $D16 2 1e-4 safe1e4ng_2ep
    step bash night1210/eval_adapter.sh out_al_lr1e4ng_2ep.gguf $D16 lr1e4ng_2ep 40
    step bash night1210/eval_adapter.sh out_al_safe1e4ng_2ep.gguf $D16 safe1e4ng_2ep 40

    # ---- B. n = 2 at lr 1e-4 (no guards): all targets versus SAFE ----
    step env GUARDS=0 TOKCE_EVERY=26 bash night1210/run_aligned.sh $N2 8 1e-4 n2_lr1e4ng_8ep
    step env GUARDS=0 TOKCE_EVERY=26 TARGETS=$SAFE bash night1210/run_aligned.sh $N2 8 1e-4 n2_safe1e4ng_8ep
    step bash night1210/eval_adapter.sh out_al_n2_lr1e4ng_8ep.gguf $N2 n2_lr1e4ng_8ep 12 --ctx
    step bash night1210/eval_adapter.sh out_al_n2_safe1e4ng_8ep.gguf $N2 n2_safe1e4ng_8ep 12 --ctx

    # ---- n = 100 at lr 1e-4 with SAFE targets ----
    step env GUARDS=0 TOKCE_EVERY=26 TARGETS=$SAFE bash night1210/run_aligned.sh $D16 8 1e-4 safe1e4ng_8ep
    step bash night1210/eval_adapter.sh out_al_safe1e4ng_8ep.gguf $D16 safe1e4ng_8ep 100 --ctx

    # ---- D (continued): the two single-exclusion sets ----
    step env GUARDS=0 TOKCE_EVERY=13 TARGETS=$NOCONV bash night1210/run_aligned.sh $D16 2 1e-4 noconv1e4ng_2ep
    step env GUARDS=0 TOKCE_EVERY=13 TARGETS=$NOGATE bash night1210/run_aligned.sh $D16 2 1e-4 nogate1e4ng_2ep
    step bash night1210/eval_adapter.sh out_al_noconv1e4ng_2ep.gguf $D16 noconv1e4ng_2ep 40
    step bash night1210/eval_adapter.sh out_al_nogate1e4ng_2ep.gguf $D16 nogate1e4ng_2ep 40

    # ---- A. finite-difference gradient audit ----
    step ninja -C "$LL/build-cpu" llama-finetune
    step python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend vk --groups 4
    step python -I night1210/grad_audit.py --adapter out_al_a2.gguf --backend cpu --groups 4

    # ---- SLOW: the same gain, reached in 8x more steps ----
    step env GUARDS=0 TOKCE_EVERY=98 bash night1210/run_aligned.sh $D16 16 2e-5 lr2e5ng_16ep
    step bash night1210/eval_adapter.sh out_al_lr2e5ng_16ep.gguf $D16 lr2e5ng_16ep 40

    # ---- n = 2 at lr 3e-5 (no guards, all targets) ----
    step env GUARDS=0 TOKCE_EVERY=26 bash night1210/run_aligned.sh $N2 8 3e-5 n2_lr3e5ng_8ep
    step bash night1210/eval_adapter.sh out_al_n2_lr3e5ng_8ep.gguf $N2 n2_lr3e5ng_8ep 12 --ctx

    # ---- C. copy control ----
    step bash night1210/run_aligned.sh night1210/copy100.txt 8 1e-5 copy100_lr1e5_8ep
    step bash night1210/eval_adapter.sh out_al_copy100_lr1e5_8ep.gguf night1210/copy100.txt copy100_lr1e5_8ep 100 --ctx

    # ---- evaluations lost earlier ----
    step bash night1210/probe_ntok_run.sh
    step bash night1210/eval_adapter.sh out_al_a2mask_8ep.gguf $D16 a2mask_8ep 100 --ctx
    step bash night1210/eval_adapter.sh out_n1210_digit_ps.gguf night1210/memo100_digit.txt packed_ps 100 --ctx
    step bash night1210/eval_adapter.sh "" $D16 base 100 --ctx
    echo "== round4 end $(date) =="
} > "$LOG" 2>&1
