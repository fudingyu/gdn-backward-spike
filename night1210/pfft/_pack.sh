#!/bin/bash
# Bundle the 4 corpora + 2 scripts for the 4090D run into one base64 file (single upload).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f pfft/_bundle.tar.gz.b64
tar czf pfft/_bundle.tar.gz prog1000_sl_al.txt prog1000_sl_trace_al.txt prog100_unseen_sl.txt prog100_unseen_sl_trace.txt make_prog1000.py score_prog_trace.py
base64 -w 76 pfft/_bundle.tar.gz > pfft/_bundle.tar.gz.b64
sha256sum pfft/_bundle.tar.gz | cut -c1-16
wc -c < pfft/_bundle.tar.gz.b64
