#!/bin/bash
# Overnight divergence-characterisation queue.
#
# Context: on the real SFT corpus the LoRA training diverges (loss -> ln(V)) after a number of
# steps that scales with 1/lr (1e-4 ~100, 1e-5 ~250, 1e-6 ~1200), independent of weight decay,
# and NOT caused by the performance work (all optimizations off gives the same trace).
# This queue isolates the remaining variables:
#   A/B  optimizer type (SGD vs AdamW)
#   C/D  model family (LFM2-230M has no GDN, only shortconv + attention)
#   E    an LR low enough that ~500 steps of progress is tiny
#   F    lr decay schedule as a practical workaround
#
# Each case: run, then print the first/last loss of every epoch.
set -u
cd "$(dirname "$0")/.."
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe

report() { # logfile label
    python -I - "$1" "$2" <<'PYEOF'
import re, sys
path, label = sys.argv[1], sys.argv[2]
try:
    raw = open(path, "rb").read().decode("utf-8", errors="replace").replace("\r", "\n")
except FileNotFoundError:
    print(f"{label}: no log"); raise SystemExit
seq = [(int(m.group(1)), float(m.group(3))) for m in re.finditer(r"data=(\d+)/(\d+) loss=([\d.]+)", raw)]
if not seq:
    print(f"{label}: NO PROGRESS LINES"); raise SystemExit
bounds = [0] + [i for i in range(1, len(seq)) if seq[i][0] < seq[i-1][0]] + [len(seq)]
parts = []
for e in range(len(bounds)-1):
    seg = seq[bounds[e]:bounds[e+1]]
    seen = {}
    for i, l in seg:
        if i not in seen: seen[i] = l
    items = sorted(seen.items())
    parts.append(f"ep{e}[{items[0][1]:.3f}->{items[-1][1]:.3f}]")
print(f"{label}: " + "  ".join(parts))
PYEOF
}

run_case() { # label model data epochs extra-args...
    local label=$1 model=$2 data=$3 epochs=$4; shift 4
    local log="run_q_${label}.log"
    local t0=$(date +%s%N)
    $L -m "$model" -f "$data" -c 256 -b 256 -ub 256 --epochs "$epochs" --val-split 0 \
       -t 8 -ngl 99 --lora-r 8 -o "out_q_${label}.gguf" "$@" > "$log" 2>&1
    local rc=$?
    local ms=$(( ($(date +%s%N)-t0)/1000000 ))
    report "$log" "$label"
    echo "   rc=$rc wall=${ms}ms"
}

echo "=== queue start $(date +%H:%M:%S) ==="
run_case sgd3  qwen35-08b-f16.gguf data_sft_v8_tiny.txt 3 -lr 0.001   -opt sgd
run_case sgd2  qwen35-08b-f16.gguf data_sft_v8_tiny.txt 3 -lr 0.01    -opt sgd
run_case lfm4  models/LFM2.5-230M-F16.gguf toy_lfm.txt 10 -lr 0.0001
run_case lfm5  models/LFM2.5-230M-F16.gguf toy_lfm.txt 10 -lr 0.00001
run_case lr7   qwen35-08b-f16.gguf data_sft_v8_tiny.txt 3 -lr 0.0000001
run_case decay qwen35-08b-f16.gguf data_sft_v8_tiny.txt 6 -lr 0.00001 -lr-min 0.0000001 -decay-epochs 3
echo "=== queue end $(date +%H:%M:%S) ==="
