# 別の操作課題の学習データを作る（scripts/conf/conf_data.py gen-data）。途中から続けられる。
#   powershell -NoProfile -WindowStyle Hidden -File scripts\conf\run_conf_data.ps1 -Run outputs\gen\CONF_data_<stamp> [-Workers 6]
# 同じ -Run でもう一度起動すると、済んだ塊の続きから作る。ログの最後に "ALL DONE exit=<code>" を書く。
param([Parameter(Mandatory = $true)][string]$Run, [int]$Workers = 6)
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$log = Join-Path $root 'outputs\conf\data\gen_data.log'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
"=== start $(Get-Date -Format s) run=$Run workers=$Workers" | Out-File -Append -Encoding utf8 $log
& "$root\.venv\Scripts\python.exe" scripts\conf\conf_data.py gen-data --workers $Workers --resume $Run *>> $log
$code = $LASTEXITCODE
"ALL DONE exit=$code $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
