#!/bin/bash
# Regenerate night1210/probe_ntok_digit_ps.txt: the forced-token breakdown for one record on the
# packed-recipe adapter (the "why does a 3-character answer come back as 4 tokens" evidence).
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
# a just-killed server lingers in the process list for a moment: poll up to 30 s, fail closed
for _ in $(seq 1 15); do
  busy=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
  [ "${busy:-1}" = "0" ] && break
  sleep 2
done
if [ "${busy:-1}" != "0" ]; then
  echo "GPU busy - another llama process is running" >&2
  exit 3
fi
export PORT=18099 SRV_NP=1
. night1210/srvlib.sh
trap 'srv_kill' EXIT
srv_start out_n1210_digit_ps.gguf night1210/srv_probe_ntok.log || { echo "server did not come up" >&2; exit 5; }
python -I night1210/probe_ntok.py --answer 060 --prompt '题0' > night1210/probe_ntok_digit_ps.txt 2>&1
echo "probe_ntok rc=$?"
