@echo off
cd /d C:\MyData\Development\ZCode\gdn-backward-spike
"C:\Program Files\Git\bin\bash.exe" night1210/run_s3c_memo_noguard.sh > night1210/s3c.log 2>&1
echo S3C_EXIT=%ERRORLEVEL% >> night1210/s3c.log
