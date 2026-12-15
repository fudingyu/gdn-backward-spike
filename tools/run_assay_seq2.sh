#!/bin/bash
# Assay #4 (after attnall finishes): attn+ffn (freeze ssm) on the SAME tail20 slice, to test the
# two-family interaction with matched data where each family alone is clean.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
while tasklist | grep -qi "llama-finetune.exe"; do sleep 20; done
bash tools/run_assay_attnffn.sh
