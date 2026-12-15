#!/bin/bash
# S6: generation exact-match for the INCUMBENT adapters on holdout20 and ood, same protocol as
# S5 will use for the new adapter. Without this the new adapter has nothing to be compared to
# on the metric that actually matters.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
D=night1210
PORT=18099
. $D/srvlib.sh

run_gen() { # tag adapter corpus
  local tag=$1 ad=$2 corpus=$3
  date +"start gen-$tag %H:%M:%S"
  srv_kill
  if ! srv_start "$ad" "$D/srv_gen_$tag.log"; then echo "gen-$tag SERVER FAIL"; srv_kill; return 1; fi
  python -I $D/eval_gen.py --corpus "$corpus" --out $D/gen_$tag.jsonl \
      --url "http://127.0.0.1:$PORT" --per-family 20 --n-predict 320 --tag "$tag" \
      > $D/gen_$tag.stdout 2>&1
  srv_kill
  python -I $D/score_gen.py --jsonl $D/gen_$tag.jsonl --out $D/score_$tag.json > $D/score_$tag.stdout 2>&1
  python -I - "$D/score_$tag.json" "$tag" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
print('gen-%s acc=%.3f (%d/%d)'%(sys.argv[2], d['acc'], d['ok'], d['n']))
for k,v in sorted(d['families'].items()):
    print('   %-5s %d/%d = %.2f %s'%(k,v['ok'],v['n'],v['acc'],v['reasons']))
PY
  date +"end   gen-$tag %H:%M:%S"
}

echo "=== S6 incumbent generation matrix $(date +%H:%M:%S) ==="
run_gen base_holdout20  ""                        $D/holdout20.txt
run_gen e5best_holdout20 out_e5_revert_ema.best.gguf $D/holdout20.txt
run_gen base_ood        ""                        $D/ood.txt
run_gen e5best_ood      out_e5_revert_ema.best.gguf $D/ood.txt
echo "=== S6 done $(date +%H:%M:%S) ==="
