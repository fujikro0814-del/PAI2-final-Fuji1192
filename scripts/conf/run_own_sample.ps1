# 別の操作課題で、ガイダンスなしの記録の再生（scripts\conf\own_sample.py）を 5 方策について実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\conf\run_own_sample.ps1 -Shard 0/2 [-Python <exe>] [-Models <方策,...>] [-DryRun]
# 方策ごとに own_sample.py --model <方策> --trials natural:302000:8 --shard <Shard> を順に実行する。MAIN の naive_measured
# （ガイダンスなしのフルロールアウト）のうちシード 302000〜302007 × 3 色（方策ごとに 24 試行、5 方策で 120 試行）を実行し直し、
# 推論 1, 4, 7, …, 28 で 15 候補のガイダンス付きのチャンクを作る。出力は outputs\conf\eval\SEL\<方策>\sample、
# 集計は scripts\conf\sel_eval_own.py・cands15_own.py。実行し直した試行が元の記録と全欄で一致するかを確かめるので、記録と同じ計算機で実行する。
# 記録したときは -Shard 0/2 と 1/2 の 2 つに分け、（方策, 分担）ごとの仕事を、E44b1 のフルロールアウト（configs\conf_eval_sel_A.txt の 1)）と
# 同じ作業用の待ち行列で、3 本ずつ・起動を 90 s ずらして実行した。その前の予備の実行（--model confR1000hv2 --trials natural:302000:1 --limit 2。
# シード 302000 の赤・緑の 2 試行）の記録もそのまま使った。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗した方策は 60 s 待って 3 回まで起動し直す。
# ログは outputs\conf\eval\SEL\logs の sample_<方策>_<分担>_<回>.log と job_sample_<分担>.log（最後の行は "ALL DONE exit=<rc>"）。
# -Python: 使う python（省くと .venv の python。ほかの python では PYTHONPATH に src とリポジトリの根を足す）。
# -DryRun: 実行するコマンドを表示するだけ。
param([Parameter(Mandatory = $true)][string]$Shard, [string]$Python = '', [string]$Models = '', [switch]$DryRun)
$ErrorActionPreference = 'Continue'
$root = Split-Path (Split-Path $PSScriptRoot)
if (-not $Python) { $Python = Join-Path $root '.venv\Scripts\python.exe' } else { $env:PYTHONPATH = "$root\src;$root" }
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$all = 'confR1000hv2', 'confR1001hv2', 'confR1002hv2', 'confR1003hv2', 'confR1004hv2'
$list = if ($Models) { @($Models -split ',' | ForEach-Object { $_.Trim() }) } else { $all }
foreach ($m in $list) { if ($m -notin $all) { throw "unknown model $m" } }
$tag = $Shard.Replace('/', 'of')
$logd = Join-Path $root 'outputs\conf\eval\SEL\logs'
if (-not $DryRun) { New-Item -ItemType Directory -Force $logd | Out-Null }
$log = Join-Path $logd "job_sample_$tag.log"
function L($m) { if ($DryRun) { Write-Host $m } else { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log } }
Set-Location $root
L "=== own_sample job start (pid $PID) shard=$Shard models=$($list -join ',') py=$Python"
$rc = 0
foreach ($m in $list) {
    $argv = @('scripts\conf\own_sample.py', '--model', $m, '--trials', 'natural:302000:8', '--shard', $Shard)
    if ($DryRun) { Write-Host "DRYRUN $Python $($argv -join ' ')"; continue }
    for ($k = 1; $k -le 3; $k++) {
        & $Python @argv *> (Join-Path $logd "sample_${m}_${tag}_$k.log")
        $rc = $LASTEXITCODE
        L "$m attempt $k exit=$rc"
        if ($rc -eq 0) { break }
        Start-Sleep 60
    }
    if ($rc -ne 0) { L "ALL DONE exit=$rc"; exit $rc }
}
L 'ALL DONE exit=0'
exit 0
