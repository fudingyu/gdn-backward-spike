#!/bin/bash
# Evaluate one adapter on the deployment condition (single-record prompt) with llama-server.
#
# usage: eval_adapter.sh <adapter|""> <corpus.txt> <tag> [n=100] [--ctx]
#   adapter ""  -> base model
#   --ctx       -> also score every record with one predecessor record in the prompt
#   THINK=1     -> use the chat template's thinking-disabled assistant prefix (base-model probe)
# Writes night1210/sng_<tag>.json (summary + per-record rows) and prints the summary.
# The server and llama-finetune share one iGPU: never run both at once.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike

AD=$1; CORPUS=$2; TAG=$3; N=${4:-100}; CTX=${5:-}

# fail closed: an empty count (ps itself failed) counts as busy. A just-killed server lingers in
# the process list for a moment, so poll up to 30 s before declaring the GPU busy.
busy_wait() {
  for _ in $(seq 1 15); do
    busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
    [ "${busy:-1}" = "0" ] && return 0
    sleep 2
  done
  return 1
}
if ! busy_wait; then
  echo "GPU busy - another llama process is running (count=${busy:-ps failed})" >&2
  exit 3
fi

export PORT=18099
# decode is latency-bound on the iGPU (~180 ms/token per request): several slots in parallel
# cut the wall clock roughly SRV_NP-fold without changing any request
export SRV_NP=${SRV_NP:-4}
. night1210/srvlib.sh
SRVLOG=night1210/srv_$TAG.log
# whatever happens below (eval crash, Ctrl-C), the server must not be left holding the iGPU
trap 'srv_kill' EXIT
srv_start "$AD" "$SRVLOG" || { echo "server did not come up:" >&2; tail -n 5 "$SRVLOG" >&2; exit 5; }

# device-lost resilience: eval_sng exits 2 after --max-fail consecutive failed records; we
# restart the server and resume from the partial output (sng_$TAG.json, written with partial=true)
TRIES=${EVAL_TRIES:-4}
rc=1
for attempt in $(seq 1 "$TRIES"); do
    RES=""
    [ "$attempt" -gt 1 ] && RES="--resume"
    python -I night1210/eval_sng.py --corpus "$CORPUS" --n "$N" --tag "$TAG" --workers "$SRV_NP" \
        --n-predict "${NPRED:-32}" $RES \
        --out "night1210/sng_$TAG.json" $CTX ${THINK:+--think}
    rc=$?
    [ "$rc" -eq 0 ] && break
    echo "eval_sng rc=$rc (attempt $attempt/$TRIES) -> restart server and resume" >&2
    srv_kill >/dev/null 2>&1 || true
    sleep 2
    if ! srv_start "$AD" "$SRVLOG"; then echo "server restart failed" >&2; break; fi
done
exit $rc
