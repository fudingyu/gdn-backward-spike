#!/bin/bash
# S2b: paired answer-NLL for the incumbent adapters, so S5's new-adapter numbers have a
# same-protocol baseline. (eval_disc already covers ranking; this covers absolute NLL and the
# gold-vs-wrong gap on 30 items per family.)
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
D=night1210
PORT=18099
. $D/srvlib.sh

run_nll() { # tag adapter
  local tag=$1 ad=$2
  date +"start nllp-$tag %H:%M:%S"
  srv_kill
  if ! srv_start "$ad" "$D/srv_nllp_$tag.log"; then echo "nllp-$tag SERVER FAIL"; srv_kill; return 1; fi
  python -I $D/eval_nll.py --corpus $D/holdout20.txt --out $D/nllp_$tag.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 20 --paired --tag "$tag" 2>&1 | tail -6
  srv_kill
  date +"end   nllp-$tag %H:%M:%S"
}

echo "=== S2b answer-NLL matrix $(date +%H:%M:%S) ==="
run_nll base  ""
run_nll e5best out_e5_revert_ema.best.gguf
echo "=== S2b done $(date +%H:%M:%S) ==="
