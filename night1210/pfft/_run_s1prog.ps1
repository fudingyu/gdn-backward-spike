$ErrorActionPreference = 'Stop'
Set-Location D:\pfft
$env:PYTHONIOENCODING = 'utf-8'
$py = 'D:\harpll-venv\Scripts\python.exe'
$arms = 'S1-attn-ans,S1-attn-trace,S1-gdn-ans,S1-gdn-trace,S1-gdn_neg-ans,S1-gdn_neg-trace'
& $py -u pfft.py --out out --arms $arms --s1-epochs 50 2>&1
"exit=$LASTEXITCODE"
"ALLDONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
