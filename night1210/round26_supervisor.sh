#!/bin/bash
# Round 26 supervisor (written 01:15 after the wt_flat bug was found):
#  Round 26's queued prog step would run with the OLD build-vk binary (built 23:07, whose
#  LLAMA_TRAIN_TOKEN_WT_FLAT is ignored because it compares against tokens.size()==n_ctx).
#  Source is already fixed (01:07, by the reviewing agent; build-cpu built).  We wait for the
#  running n200uniq_384ep to finish, stop the round26 script before it can launch the prog
#  step, rebuild build-vk, evaluate n200, then run the masked prog 192 ep with the new binary.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
export PATH="/c/winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3/mingw64/bin:$PATH"
SCHED="-lr-min 2e-6 -decay-epochs 16"
LOG=night1210/round26b.log
SENT=night1210/.keepawake_round26b
touch "$SENT"
powershell -NoProfile -ExecutionPolicy Bypass -File night1210/keepawake.ps1 \
    -Sentinel "$(cygpath -w "$PWD/$SENT")" >/dev/null 2>&1 &
trap 'rm -f "$SENT"' EXIT
step() { echo "-- $* ($(date +%H:%M:%S))"; "$@"; echo "   rc=$? ($(date +%H:%M:%S))"; }

{
    echo "== round26b supervisor start $(date) =="
    until grep -qa "run n200uniq_384ep: rc=" night1210/round26.log 2>/dev/null; do sleep 5; done
    echo "n200uniq_384ep finished at $(date +%H:%M:%S); stopping round26 before its prog step"

    # stop the round26 script chain (bash wrappers with night1210/run_round26.sh in their command line)
    pids=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*night1210/run_round26.sh*' } | Select-Object -ExpandProperty ProcessId)" 2>/dev/null | tr -d '\r')
    echo "round26 pids: $pids"
    for p in $pids; do taskkill //F //T //PID "$p" >/dev/null 2>&1 || true; done
    sleep 2

    # make sure no llama process is left holding the GPU (eval may have started)
    for i in 1 2 3 4 5 6 7 8 9 10; do
        n=$(ps -W 2>/dev/null | grep -cE "llama-(finetune|server|perplexity)")
        [ "$n" = "0" ] && break
        taskkill //F //IM llama-server.exe >/dev/null 2>&1 || true
        taskkill //F //IM llama-finetune.exe >/dev/null 2>&1 || true
        sleep 2
    done
    rm -f night1210/.keepawake_round26

    echo "== rebuilding build-vk with the wt_flat fix =="
    ( cd /c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp && ninja -C build-vk llama-finetune ) >> "$LOG" 2>&1
    echo "   rebuild rc=$? ($(date +%H:%M:%S))"

    echo "== n200uniq_384ep eval =="
    step bash night1210/eval_adapter.sh out_al_n200uniq_384ep.gguf night1210/digit16_uniq200.txt n200uniq_384ep 200 --ctx

    echo "== prog100_al_192ep_mask (masked + GGML_OPT_REVERT_RESET_T=1) =="
    step env GUARDS=1 TOKCE=0 RECLEN=96 CTX_PAD=64 \
        LLAMA_TRAIN_TOKEN_WT_FLAT=night1210/wt_flat_prog100_al.bin \
        GGML_OPT_REVERT_RESET_T=1 EXTRA="$SCHED" \
        bash night1210/run_aligned.sh night1210/prog100_al.txt 192 2e-5 prog100_al_192ep_mask 192
    sleep 15
    echo "  wt_flat load line (must say 9888 entries):"
    grep -a "flat token weights" night1210/al_prog100_al_192ep_mask.log | head -2

    step bash night1210/eval_adapter.sh out_al_prog100_al_192ep_mask.gguf night1210/prog100_al.txt prog100_al_192ep_mask 100 --ctx

    echo "== round26b end $(date) =="
} > "$LOG" 2>&1
