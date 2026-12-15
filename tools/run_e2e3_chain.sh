#!/bin/bash
# Strictly serialized chain: E2 (directional guard) -> E3 (per-tensor b lr). The previous
# "silent deaths" were sibling scripts' image-wide taskkills colliding with concurrent runs;
# a single chain task guarantees GPU exclusivity and no cross-kills.
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_e2_dwrenorm.sh
bash /c/MyData/Development/ZCode/gdn-backward-spike/tools/run_e3_bscale.sh
date +"E2-E3 CHAIN DONE"
