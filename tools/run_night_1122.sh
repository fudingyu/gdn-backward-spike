#!/bin/bash
# Night chain 11/22: A1 (m/v reset @600 + lr/2, full pass) -> A2 (reset only, cap 1300)
# -> A3 (lr-only control, cap 1300) -> B (2-epoch deliverable run). Sequential, GPU-exclusive.
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_reset_a1.sh
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_reset_a2.sh
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_reset_a3.sh
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_epoch2_b.sh
date +"CHAIN 1122 DONE"
