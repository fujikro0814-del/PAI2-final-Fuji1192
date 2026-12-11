# 別の操作課題で、掴み損ねの分岐点から参照チャンクつきの分岐ロールアウト（conf_eval.py branch --s3）を、5 方策について実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\conf\run_s3_own.ps1 -Shard 0/2 [-WaitLog <log>] [-Python <exe>] [-Models <方策,...>]
# 5 つの R の方策で、conf_eval.py branch --s3 --only-kind NAT_GM（E44b5、分岐点 B1）。試行は MAIN と同じ（natural:300000:100、上限 90 s）。
# 同じプロセスで 3 条件を実行する：A（RTC のまま、参照チャンクつき）、B（参照チャンクのグリッパが開く最初の推論 n_R で、
# チャンクのグリッパ成分を参照チャンクに置き換える）、C（n_R のチャンク全体を参照チャンクに置き換える）。
# 条件 A の記録（E44b5_NAT_S3A）は、把持後停止の分岐ロールアウトの比べ（s6_analysis.py）にも使う。
# -WaitLog: そのログに "ALL DONE" が出るまで待ってから始める（計算機のメモリの上限を超えないため）。
# 済んだシードは飛ばすので、もう一度起動すると続きから実行する。失敗した方策は起動し直す（全部で最大 6 回）。
# ログの最後の行は "ALL DONE exit=<rc>"。止めるときは outputs\conf\eval\MAIN\STOP_S3 を作る。
# -Python: 使う python（別の計算機で実行するとき）。
# -Models: この方策だけを実行する（カンマ区切り、例 confR1003hv2）。ログの名前に印が付く（job_1of2_R1003.log）ので、
#   1 つの分割を方策ごとに別の計算機で実行できる。方策ごとの試行は -Models がないときと同じ。
param([Parameter(Mandatory = $true)][string]$Shard, [string]$WaitLog = '', [string]$Python = '', [string]$Models = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path (Split-Path $PSScriptRoot)
$py = if ($Python) { $Python } else { Join-Path $root '.venv\Scripts\python.exe' }
$all = 'confR1000hv2', 'confR1001hv2', 'confR1002hv2', 'confR1003hv2', 'confR1004hv2'
$list = if ($Models) { @($Models -split ',' | ForEach-Object { $_.Trim() }) } else { $all }
foreach ($m in $list) { if ($m -notin $all) { throw "unknown model $m" } }
$tag = $Shard.Replace('/', 'of')
if ($Models) { $tag += '_' + (($list | ForEach-Object { $_ -replace '^confR(\d+)hv2$', 'R$1' }) -join '') }
$logd = Join-Path $root 'outputs\conf\eval\MAIN\s3_logs'
New-Item -ItemType Directory -Force $logd | Out-Null
$log = Join-Path $logd "job_$tag.log"
$stop = Join-Path $root 'outputs\conf\eval\MAIN\STOP_S3'
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
Set-Location $root
L "=== S3 own job start (pid $PID) shard=$Shard models=$($list -join ',') wait=$WaitLog py=$py"
if ($WaitLog) {
    while (-not ((Test-Path $WaitLog) -and (Select-String -Path $WaitLog -Pattern 'ALL DONE' -Quiet))) {
        if (Test-Path $stop) { L 'STOP_S3 -> stopped'; L 'ALL DONE exit=3'; exit 3 }
        Start-Sleep 120
    }
    L 'wait finished'
}
$starts = 0
$rc = 0
foreach ($m in $list) {
    while ($true) {
        if (Test-Path $stop) { L 'STOP_S3 -> stopped'; L 'ALL DONE exit=3'; exit 3 }
        $starts++
        & $py -u scripts\conf\conf_eval.py branch --exp MAIN --model $m --levels naive,E44b5 --induce NAT --s3 --only-kind NAT_GM `
            --trials natural:300000:100 --time-limit 90 --shard $Shard *>> (Join-Path $logd "$m`_$tag.out")
        $rc = $LASTEXITCODE
        L "$m exit=$rc (start $starts)"
        if ($rc -eq 0) { break }
        if ($starts -ge 6) { L "ALL DONE exit=$rc"; exit $rc }
        Start-Sleep 30
    }
}
L 'ALL DONE exit=0'
exit 0
