@echo off
cd /d C:\MyData\Development\ZCode\gdn-backward-spike
"C:\Program Files\Git\bin\bash.exe" night1210/run_s3e_memo_wide.sh > night1210/s3e.log 2>&1
echo S3E_EXIT=%ERRORLEVEL% >> night1210/s3e.log
