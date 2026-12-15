#!/bin/bash
# usage: p0_submit.sh <tag> [ENV=VAL ...]
# runs 1 epoch toy_5x c=256 with GGML_SCHED_TIMING and reports steady-state per-step split
set -u
tag=$1; shift
mkdir -p ./p0tmp
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
env "$@" GGML_SCHED_TIMING=1 $L -m qwen35-08b-f16.gguf -f toy_5x.txt \
  -c 256 -b 256 -ub 256 --epochs 1 --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 \
  -o out_p0_$tag.gguf > run_p0_$tag.log 2>&1
echo "EXIT=$? tag=$tag env=[$*]"
grep -a "^SCHED_TIMING" run_p0_$tag.log | awk '{for(i=1;i<=NF;i++){split($i,kv,"=");v[kv[1]]=kv[2]} print v["nodes"], v["splits"], v["plan"], v["compute"]}' > ./p0tmp/p0_$tag.tab
grep -a "^SCHED_SYNC" run_p0_$tag.log | awk '{split($2,kv,"="); print kv[2]}' > ./p0tmp/p0_$tag.sync
python -I - "$tag" <<'EOF'
import sys, statistics
tag=sys.argv[1]
rows=[l.split() for l in open(f"./p0tmp/p0_{tag}.tab")]
rows=[ (int(r[0]),int(r[1]),float(r[2]),float(r[3])) for r in rows]
steady=[r for r in rows if r[0]>10000][1:]     # drop measure graphs + the first (cold) training graph
sync=[float(x) for x in open(f"./p0tmp/p0_{tag}.sync")]
sync=[s for s in sync if s>0.05]
if not steady: sys.exit("no steady graphs")
comp=[r[3] for r in steady]
print(f"{tag}: graphs={len(steady)} nodes={steady[0][0]} splits={steady[0][1]} "
      f"plan={statistics.mean(r[2] for r in steady):.2f} ms "
      f"compute_med={statistics.median(comp):.1f} ms (min {min(comp):.1f} max {max(comp):.1f}) "
      f"sync={statistics.mean(sync):.1f} ms -> step_med={statistics.median(comp)+statistics.mean(sync):.1f} ms")
EOF
md5sum out_p0_$tag.gguf 2>/dev/null | awk '{print "adapter md5 "$1}'
