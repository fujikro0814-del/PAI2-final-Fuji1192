# 別の操作課題の SmolVLA の学習（scripts/conf/conf_train.py start）を、1 つずつ順に実行する。途中から続けられる。
#   powershell -NoProfile -WindowStyle Hidden -File scripts\conf\run_conf_train.ps1 -Machine A -Runs R1000,N1000 [-Python <python.exe>] [-Data base|hover2]
# outputs\conf\train_wrap\train_conf<kind>s<seed>.json に "exit": 0 とある学習は飛ばすので、もう一度起動すると
# 次の終わっていない学習から続ける（途中で切れた学習はステップ 0 からやり直す）。
# -Python: 別の計算機で、別の venv の python を使うとき。そのときは PYTHONPATH をこのリポジトリの src に向ける。
# -Data: conf_train.py の --data（hover2 はスクリプトが物の真上で手首を回したデータ。記録は train_conf<kind>s<seed>hv2.json）。
# 今の学習の後で止めるときは outputs\conf\STOP_TRAIN を作る。ログの最後に "ALL DONE exit=<code>" を書く。
param([Parameter(Mandatory = $true)][string]$Machine, [Parameter(Mandatory = $true)][string[]]$Runs, [string]$Python = '',
      [ValidateSet('base', 'hover2')][string]$Data = 'base')
$suffix = @{ base = ''; hover2 = 'hv2' }[$Data]
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$log = Join-Path $root "outputs\conf\train_run_$Machine.log"
$stop = Join-Path $root 'outputs\conf\STOP_TRAIN'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
if (-not $Python) { $Python = Join-Path $root '.venv\Scripts\python.exe' } else { $env:PYTHONPATH = "$root\src;$root" }
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
$Runs = @($Runs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
L "=== start machine=$Machine runs=$($Runs -join ',') data=$Data python=$Python"
$code = 0
foreach ($r in $Runs) {
    if ($r -notmatch '^([NR])(\d+)$') { L "STOP: bad run name $r"; $code = 3; break }
    $kind = $Matches[1]; $seed = $Matches[2]
    $wrap = Join-Path $root "outputs\conf\train_wrap\train_conf$kind`s$seed$suffix.json"
    if ((Test-Path $wrap) -and (Select-String -Path $wrap -Pattern '"exit": 0' -Quiet)) { L "skip $r (done)"; continue }
    if (Test-Path $stop) { L "STOP_TRAIN found; not starting $r"; break }
    L "train $r"
    & $Python scripts\conf\conf_train.py start $kind $seed --data $Data *>> (Join-Path $root "outputs\conf\train_run_${Machine}_$r$suffix.out")
    $c = $LASTEXITCODE
    L "end $r exit=$c"
    if ($c -ne 0) { $code = $c; break }
}
L "ALL DONE exit=$code"
