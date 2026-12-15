#!/bin/bash
# In-graph dx tok_embd isolation: pure-env variations, 1 epoch toy_5x c=256.
# Reports the `grad for result_norm` node time per graph from the perf dump.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe
tag=$1; shift
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_NODES=nodes_$tag.txt env "$@" \
  $L -m qwen35-08b-f16.gguf -f toy_5x.txt -c 256 -b 256 -ub 256 --epochs 1 --val-split 0 \
     -lr 0.0001 -t 8 -ngl 99 --lora-r 8 -o out_dx_$tag.gguf > run_dx_$tag.log 2>&1
rc=$?
python -I - "$tag" <<'PYEOF'
import sys, statistics, re
tag=sys.argv[1]
rows=[]
cur=None
for line in open(f"nodes_{tag}.txt", encoding="utf-8", errors="replace"):
    if line.startswith("G "):
        cur=int(line.split()[1]); continue
    p=line.split()
    if not p or p[0]!="N" or len(p)<9: continue
    name=" ".join(p[8:-1])
    if name=="grad for result_norm":
        try: rows.append((cur,float(p[-1])))
        except ValueError: pass
rows=[r for r in rows if r[0]>=2]
if not rows:
    print(f"{tag}: NO dx tok_embd node found"); sys.exit()
v=[r[1] for r in rows]
print(f"{tag:>12}: dx tok_embd = {statistics.median(v)/1000:7.1f} ms  (n={len(v)}, min {min(v)/1000:.1f} max {max(v)/1000:.1f})")
PYEOF
echo "  rc=$rc  md5=$(md5sum out_dx_$tag.gguf | cut -d' ' -f1)"
