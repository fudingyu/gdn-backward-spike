#!/bin/bash
# Launch the night-1210 chain DETACHED so it survives the end of the interactive session.
#
#   bash night1210/launch.sh            # start now
#   bash night1210/launch.sh 23:00      # wait for 23:00 local, then start
#
# Detachment uses PowerShell Start-Process (verified: `cmd /c start` hangs under this shell,
# `Start-Process` returns immediately and the child keeps writing after the parent exits).
# Every stage tees to night1210/stage_*.log; the whole run appends to night1210/chain.log.
set -u
cd /c/MyData/Development/ZCode/gdn-backward-spike
D=night1210
BASH='C:\Program Files\Git\bin\bash.exe'
ROOTW='C:\MyData\Development\ZCode\gdn-backward-spike'

if [ $# -ge 1 ]; then
  target=$1
  echo "waiting for $target (now $(date +%H:%M))"
  while :; do
    now=$(date +%H:%M)
    if [[ ! "$now" < "$target" ]]; then break; fi
    sleep 30
  done
fi

if ps -W 2>/dev/null | grep -qE "llama-(server|finetune|perplexity)"; then
  echo "ABORT: a llama GPU process is already running:"
  ps -W 2>/dev/null | grep -E "llama-(server|finetune|perplexity)"
  exit 1
fi

cat > $D/_chain_wrapper.bat <<BAT
@echo off
cd /d $ROOTW
"$BASH" night1210/run_chain.sh > night1210\\chain.log 2>&1
echo CHAIN_EXIT=%ERRORLEVEL% >> night1210\\chain.log
BAT

powershell -NoProfile -Command "Start-Process -FilePath 'C:\\Windows\\System32\\cmd.exe' -ArgumentList '/c','$ROOTW\\night1210\\_chain_wrapper.bat' -WindowStyle Hidden"
sleep 10
echo "--- chain.log head ---"
head -20 $D/chain.log 2>/dev/null || echo "(chain.log not yet written)"
