#!/bin/bash
# Overnight chain: wait for any running llama-finetune (task 2) to finish, then launch v3.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
for i in $(seq 1 400); do
    if ! tasklist | grep -qi llama-finetune; then
        break
    fi
    sleep 20
done
sleep 5
if tasklist | grep -qi llama-finetune; then
    echo "chain: previous run still alive after wait, aborting"
    exit 1
fi
echo "chain: slot free at $(date +%H:%M:%S), launching v3"
bash tools/run_real_full_v3.sh
