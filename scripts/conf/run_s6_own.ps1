# 別の操作課題で、記録を再生して分岐点の後に設定を切り替える条件（conf_eval.py s6）を、5 方策について実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\conf\run_s6_own.ps1 -Part first -Models confR1000hv2,confR1002hv2 [-WaitLog <log>] [-Python <exe>]
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\conf\run_s6_own.ps1 -Part bd [-Models ...]
# -Part first: conf_eval.py s6 --part first（E44b5_NAT_S3A の記録から、条件 Ze・He・Zl・H0 を実行する）、-Part bd: 落下の BD から 3 条件。
# 試行は MAIN と同じ（natural:300000:100、上限 90 s）。済んだ試行は飛ばすので、もう一度起動すると続きから実行する。
# 失敗した方策は起動し直す（全部で最大 6 回）。ログの最後の行は "ALL DONE exit=<rc>"。
# 止めるときは outputs\conf\eval\MAIN\STOP_S6 を作る（python も試行の間で止まり、exit 3）。
# -WaitLog: そのログに "ALL DONE" が出るまで待ってから始める。-Python: 使う python（別の計算機で実行するとき）。
param([Parameter(Mandatory = $true)][ValidateSet('first', 'bd')][string]$Part, [string]$Models = '', [string]$WaitLog = '',
      [string]$Python = '', [string]$Shard = '0/1')
$ErrorActionPreference = 'Continue'
$root = Split-Path (Split-Path $PSScriptRoot)
$py = if ($Python) { $Python } else { Join-Path $root '.venv\Scripts\python.exe' }
$all = 'confR1000hv2', 'confR1001hv2', 'confR1002hv2', 'confR1003hv2', 'confR1004hv2'
$list = if ($Models) { @($Models -split ',' | ForEach-Object { $_.Trim() }) } else { $all }
foreach ($m in $list) { if ($m -notin $all) { throw "unknown model $m" } }
$tag = $Part + '_' + (($list | ForEach-Object { $_ -replace '^confR(\d+)hv2$', 'R$1' }) -join '') + '_' + $Shard.Replace('/', 'of')
$logd = Join-Path $root 'outputs\conf\eval\MAIN\s6_logs'
New-Item -ItemType Directory -Force $logd | Out-Null
$log = Join-Path $logd "job_$tag.log"
$stop = Join-Path $root 'outputs\conf\eval\MAIN\STOP_S6'
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
Set-Location $root
L "=== S6 own job start (pid $PID) part=$Part models=$($list -join ',') shard=$Shard wait=$WaitLog py=$py"
if ($WaitLog) {
    while (-not ((Test-Path $WaitLog) -and (Select-String -Path $WaitLog -Pattern 'ALL DONE' -Quiet))) {
        if (Test-Path $stop) { L 'STOP_S6 -> stopped'; L 'ALL DONE exit=3'; exit 3 }
        Start-Sleep 120
    }
    L 'wait finished'
}
$starts = 0
$rc = 0
foreach ($m in $list) {
    while ($true) {
        if (Test-Path $stop) { L 'STOP_S6 -> stopped'; L 'ALL DONE exit=3'; exit 3 }
        $starts++
        & $py -u scripts\conf\conf_eval.py s6 --part $Part --exp MAIN --src-exp MAIN --model $m --trials natural:300000:100 `
            --time-limit 90 --shard $Shard *>> (Join-Path $logd "$m`_$tag.out")
        $rc = $LASTEXITCODE
        L "$m exit=$rc (start $starts)"
        if ($rc -eq 0) { break }
        if ($rc -eq 3) { L 'ALL DONE exit=3'; exit 3 }
        if ($starts -ge 6) { L "ALL DONE exit=$rc"; exit $rc }
        Start-Sleep 30
    }
}
L 'ALL DONE exit=0'
exit 0
