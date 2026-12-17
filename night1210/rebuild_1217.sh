#!/bin/bash
set -u
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
L=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp
cd "$L"
echo "== rebuild $(date) =="
ninja -C build-vk llama-finetune 2>&1 | tail -n 6; echo "vk rc=${PIPESTATUS[0]}"
ninja -C build-cpu llama-finetune 2>&1 | tail -n 6; echo "cpu rc=${PIPESTATUS[0]}"
cd /c/MyData/Development/ZCode/gdn-backward-spike
echo "== regfix_1ep $(date) =="
env GUARDS=1 TOKCE=0 EXTRA="-lr-min 2e-6 -decay-epochs 16" bash night1210/run_aligned.sh night1210/dose20.txt 1 2e-5 regfix_1ep 32 2>&1 | grep -aE "epoch-end|B_RENORM|A_RENORM|DW_RENORM|REVERT|rc="
rm -f out_al_regfix_1ep.gguf
echo "== rebuild_1217 end $(date) =="
