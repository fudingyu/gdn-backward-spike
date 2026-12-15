#!/bin/bash
# S2: discriminative matrix - can each adapter pick the right answer for THIS prompt?
# K=4 candidates per item (gold + 3 other items' answers from the same family, so every
# candidate is a well-formed in-distribution string). Reports top1 vs chance and the
# prompt-swap penalty.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
D=night1210
PORT=18099
. $D/srvlib.sh

run_disc() { # tag adapter corpus per_family
  local tag=$1 ad=$2 corpus=$3 npf=$4
  date +"start disc-$tag %H:%M:%S"
  srv_kill
  if ! srv_start "$ad" "$D/srv_disc_$tag.log"; then echo "disc-$tag SERVER FAIL"; srv_kill; return 1; fi
  python -I $D/eval_disc.py --corpus "$corpus" --out $D/disc_$tag.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family "$npf" --k 4 --tag "$tag" \
      2>&1 | tee $D/disc_$tag.stdout | tail -6
  srv_kill
  date +"end   disc-$tag %H:%M:%S"
}

echo "=== S2 discriminative matrix $(date +%H:%M:%S) ==="
run_disc base  ""                          $D/holdout20.txt 12
run_disc dbest out_shuffle_d.best.gguf     $D/holdout20.txt 12
run_disc d7best out_shuffle_d7.best.gguf   $D/holdout20.txt 12
run_disc e5best out_e5_revert_ema.best.gguf $D/holdout20.txt 12
echo "=== S2 done $(date +%H:%M:%S) ==="
