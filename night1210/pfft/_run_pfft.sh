#!/bin/bash
# P-FFT + S1-PROG chain on the 4090D. No setsid/nohup (the PTY session end would kill it):
# launched via `setsid nohup bash _run_pfft.sh` is unsafe here, so the launcher below uses
# python -c subprocess.Popen(start_new_session=True) with stdin/stdout detached.
set -u
cd /root/pfft
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[pfft] start $(date +%F' '%T)"
python -u pfft.py --selftest 2>&1 | tail -n 8
echo "[pfft] selftest rc=${PIPESTATUS[0]}"
python -u pfft.py --out out 2>&1
echo "[pfft] main rc=$?"
mkdir -p /root/sj-fs/pfft_s1prog
cp -f out/*.json /root/sj-fs/pfft_s1prog/ 2>/dev/null
echo "[pfft] backup: $(ls /root/sj-fs/pfft_s1prog | tr '\n' ' ')"
echo "[pfft] PFFT_ALLDONE $(date +%F' '%T)"
