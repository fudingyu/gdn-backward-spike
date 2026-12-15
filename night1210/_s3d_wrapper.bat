@echo off
cd /d C:\MyData\Development\ZCode\gdn-backward-spike
"C:\Program Files\Git\bin\bash.exe" night1210/run_s3d_memo40.sh > night1210/s3d.log 2>&1
echo S3D_EXIT=%ERRORLEVEL% >> night1210/s3d.log
