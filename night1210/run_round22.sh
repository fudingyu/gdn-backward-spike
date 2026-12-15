#!/bin/bash
# Round 22 (2026-12-14 evening): is the crosstalk caused by shared characters in the keys?
#
# Evidence (permutation test on the two long n=100 runs, 4000-10000 shuffles): wrong answers land
# on another item's answer far more often than chance when the two KEYS share a digit
# (25 vs 9.1 expected at 384 ep; 44 vs 16.3 at 256 ep). "Same ones digit, different tens digit"
# alone is 13 vs 4.3 -- those pairs are never in the same training window, so window co-occurrence
# cannot explain it. Pure numeric closeness has no independent support.
#
# Corpus: digit16_uniq.txt -- same 100 items, same answers, same "题" prefix, but the two key
# digits are replaced by two characters, and all 200 characters are distinct across the 100 keys.
# Every record is exactly 16 tokens (verified record by record; two-character merges were
# repaired). So no two keys share any token.
#
# Baseline: n100long_384ep -> 52/100, 48 wrong, all 48 crosstalk.
# Pre-registered: >= 65/100  => shared key tokens are a main cause of crosstalk;
#                45-60/100  => key sharing is not the bottleneck, and the contrastive objective
#                              should use general hard negatives instead of digit-sharing keys.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round22.log
SENT=night1210/.keepawake_round22
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT

step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round22 start $(date) =="
    step env GUARDS=1 TOKCE=0 EXTRA="$SCHED" bash night1210/run_aligned.sh night1210/digit16_uniq.txt 384 2e-5 n100uniq_384ep 32
    step bash night1210/eval_adapter.sh out_al_n100uniq_384ep.gguf night1210/digit16_uniq.txt n100uniq_384ep 100 --ctx
    echo "== round22 end $(date) =="
} > "$LOG" 2>&1
