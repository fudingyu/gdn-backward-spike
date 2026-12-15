@echo off
cd /d C:\MyData\Development\ZCode\gdn-backward-spike
"C:\Program Files\Git\bin\bash.exe" night1210/run_chain.sh > night1210\chain.log 2>&1
echo CHAIN_EXIT=%ERRORLEVEL% >> night1210\chain.log
