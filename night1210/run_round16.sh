#!/bin/bash
# Round 16 (2026-12-13 late): static MemFT-OT (per-token weights, no new op).
#
#  Implementation: the training labels are a dense one-hot; writing w instead of 1.0 scales that
#  position's CE and gradient by w (w=0 == "not supervised"). Weight table = 100 records x 16
#  positions, keyed by the record's index digits. Env: LLAMA_TRAIN_TOKEN_WT (default unset =>
#  bit-identical; verified: 1-epoch default 1.86282, all-ones file 1.86282).
#
#  Mask (wt_memft_n20.bin): w=0 where the phase-1 mean CE < ln2 (mastered), else 1; 231 of 4681
#  sampled (record, position) entries masked. Answer positions (11,12) stay at 1 (CE ~1.0-1.7),
#  and so do the prompt's index digits (loc 4,5; CE 1.4-2.6) -- they are unpredictable by
#  construction, which is a flaw in MemFT's "high CE => train it" heuristic on a KV task.
#
#  Both arms continue from the SAME phase-1 adapter (out_al_n20tail2_160ep.gguf, exact 6/20) for
#  96 more epochs, so the only differences are (a) masking vs (b) not masking:
#     n20memft_96ep     weights = wt_memft_n20.bin
#     n20memftctl_96ep  weights = wt_ones.bin
#
#  Pre-registered: mask > control by >= 3 items => concentration helps at token level; mask <=
#  control => MemFT does not help this task at this scale, and the SFT line closes.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round16.log
SENT=night1210/.keepawake_round16
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round16 start $(date) =="

    step env GUARDS=1 TOKCE=0 LLAMA_TRAIN_INIT_LORA=out_al_n20tail2_160ep.gguf \
        LLAMA_TRAIN_TOKEN_WT=night1210/wt_memft_n20.bin EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20memft_96ep 32
    step bash night1210/eval_adapter.sh out_al_n20memft_96ep.gguf night1210/dose20.txt n20memft_96ep 20 --ctx

    step env GUARDS=1 TOKCE=0 LLAMA_TRAIN_INIT_LORA=out_al_n20tail2_160ep.gguf \
        LLAMA_TRAIN_TOKEN_WT=night1210/wt_ones.bin EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/dose20.txt 96 2e-5 n20memftctl_96ep 32
    step bash night1210/eval_adapter.sh out_al_n20memftctl_96ep.gguf night1210/dose20.txt n20memftctl_96ep 20 --ctx

    echo "== round16 end $(date) =="
} > "$LOG" 2>&1
