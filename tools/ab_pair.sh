#!/bin/bash
# Interleaved A/B pairing for this machine: it drifts by tens of percent, so only paired
# deltas mean anything. Runs A,B,A,B (both orders if --reverse), retries a run once on the
# transient OOM that appears right after a killed process, and prints per-pair deltas + md5.
#
# Usage:
#   bash tools/ab_pair.sh --tag NAME --data toy_5x.txt --epochs 5 --configs "A" "B[:ENV=V]"
#   e.g. bash tools/ab_pair.sh --tag cache --data toy_5x.txt --epochs 5 \
#            --configs "off" "on:GGML_CACHE_FROZEN_TRANSPOSES=1"
#
# Notes:
#  - Every run writes out_<tag>_<cfg>.gguf; md5 must match between configs unless the change
#    is expected to alter numbers.
#  - The first run of a batch pays shader compilation; pass --warmup to burn one throwaway run.
set -u
cd "$(dirname "$0")/.."
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=${LLAMA_FINETUNE:-/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-finetune.exe}

tag=ab; data=toy_5x.txt; epochs=5; warmup=0; reverse=0; ctx=256
configs=()
while [ $# -gt 0 ]; do
    case $1 in
        --tag) tag=$2; shift 2;;
        --data) data=$2; shift 2;;
        --epochs) epochs=$2; shift 2;;
        --ctx) ctx=$2; shift 2;;
        --warmup) warmup=1; shift;;
        --reverse) reverse=1; shift;;
        --configs) shift; while [ $# -gt 0 ] && [ "${1:0:2}" != "--" ]; do configs+=("$1"); shift; done;;
        *) echo "unknown arg: $1"; exit 2;;
    esac
done
[ ${#configs[@]} -ge 2 ] || { echo "need >=2 configs"; exit 2; }

bash tools/gpu_stat.sh --quiet || { echo "refusing to measure while the GPU is busy"; exit 1; }

run_once() { # cfg evs...
    local cfg=$1; shift
    local -a envs=()
    for e in "$@"; do [ -n "$e" ] && envs+=("$e"); done
    local t0=$(date +%s%N)
    env "${envs[@]}" "$L" -m qwen35-08b-f16.gguf -f "$data" -c "$ctx" -b "$ctx" -ub "$ctx" \
        --epochs "$epochs" --val-split 0 -lr 0.0001 -t 8 -ngl 99 --lora-r 8 \
        -o "out_${tag}_${cfg}.gguf" > "run_${tag}_${cfg}.log" 2>&1
    local ms=$(( ($(date +%s%N)-t0)/1000000 ))
    if [ ! -f "out_${tag}_${cfg}.gguf" ]; then
        echo "FAIL"; return 1
    fi
    echo "$ms"
}

declare -A WALL MD5
declare -A R1 R2
for round in 1 2; do
    order=("${configs[@]}")
    if [ $reverse -eq 1 ] && [ $round -eq 2 ]; then
        order=()
        for ((i=${#configs[@]}-1;i>=0;i--)); do order+=("${configs[$i]}"); done
    fi
    for spec in "${order[@]}"; do
        cfg=${spec%%:*}; envs=${spec#*:}
        [ "$envs" = "$spec" ] && envs=""
        if [ "$warmup" -eq 1 ] && [ $round -eq 1 ] && [ "$cfg" = "${configs[0]%%:*}" ]; then
            # burn one throwaway run so the first measured run is warm
            run_once "${cfg}warm" $envs >/dev/null
        fi
        for attempt in 1 2; do
            ms=$(run_once "$cfg" $envs) && break
            echo "  ($cfg attempt $attempt hit the transient OOM, retrying)"; sleep 4
        done
        [ "$ms" = "FAIL" ] && { echo "run $cfg failed"; exit 1; }
        md5=$(md5sum "out_${tag}_${cfg}.gguf" | cut -d' ' -f1)
        WALL[$cfg]+="$ms "; MD5[$cfg]=$md5
        if [ $round -eq 1 ]; then R1[$cfg]=$ms; else R2[$cfg]=$ms; fi
        echo "  round$round $cfg ${ms}ms md5=$md5"
    done
done

echo
echo "== summary =="
for cfg in "${configs[@]}"; do
    c=${cfg%%:*}
    echo "$c  round1=${R1[$c]}ms  round2=${R2[$c]}ms  md5=${MD5[$c]}"
done
echo
echo "== paired deltas (B relative to A, per round) =="
a=${configs[0]%%:*}; b=${configs[1]%%:*}
python -I - "$a" "${R1[$a]}" "${R1[$b]}" "${R2[$a]}" "${R2[$b]}" <<'PYEOF'
import sys
a, a1, b1, a2, b2 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
for i,(x,y) in enumerate(((a1,b1),(a2,b2)),1):
    print(f"  round{i}: {a} {x:.0f}ms -> B {y:.0f}ms = {(y-x)/x*100:+.1f}%")
print(f"  mean: {((b1-a1)/a1 + (b2-a2)/a2)/2*100:+.1f}%")
PYEOF
