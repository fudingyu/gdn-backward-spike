#!/bin/bash
# Is the GPU available for a measurement? Any other training/inference process makes wall
# clock meaningless on this shared iGPU (the LSA speculative-decoding run alone costs +-20%).
#
# Usage: bash tools/gpu_stat.sh [--quiet]
# Exit: 0 = idle enough to measure, 1 = busy (do not trust wall clock).
set -u
quiet=${1:-}

procs=$(tasklist 2>/dev/null | grep -iE "llama-|test-backend|llama-server" || true)
mem=$(powershell -NoProfile -Command '(systeminfo | Select-String "可用的物理内存","Available Physical Memory").Line' 2>/dev/null | head -1 | tr -d '\r')

if [ -z "$procs" ]; then
    [ "$quiet" = "--quiet" ] || { echo "GPU: no llama processes"; echo "$mem"; }
    exit 0
fi

# llama-finetune is what this measurement itself uses; anything else is a co-tenant.
co=$(echo "$procs" | grep -viE "llama-finetune" || true)
if [ -z "$co" ]; then
    [ "$quiet" = "--quiet" ] || { echo "only our own finetune running:"; echo "$procs"; }
    exit 0
fi

echo "WARNING: another process is using the GPU - wall clock is NOT trustworthy:"
echo "$co"
echo "$mem"
echo "Wait for it to finish, or use node-level evidence + interleaved pairing only."
exit 1
