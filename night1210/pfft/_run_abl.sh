#!/bin/bash
# Ablation chain (runs after the P-FFT chain): A1 then A2, 10 ep each, no guards.
set -u
cd /root/pfft
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[abl] start $(date +%F' '%T)"
python -u pfft.py --out out --arms A1-bs16-lr2e5-r8,A2-bs1-lr2e5-r8 2>&1
echo "[abl] main rc=$?"
cp -f out/*.json /root/sj-fs/pfft_s1prog/ 2>/dev/null
echo "[abl] ABL_ALLDONE $(date +%F' '%T)"
