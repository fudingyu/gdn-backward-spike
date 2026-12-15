#!/bin/bash
# Overnight chain: v4 (freeze-ssm) then v5 (lr 3e-6), back to back.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
date +"chain start %H:%M:%S"
bash tools/run_real_full_v4.sh
date +"v4 done, launching v5 %H:%M:%S"
bash tools/run_real_full_v5.sh
date +"v5 done %H:%M:%S"
