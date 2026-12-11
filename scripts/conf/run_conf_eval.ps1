# 別の操作課題の評価（scripts/conf/conf_eval.py）を、並列の作業者で実行する。途中から続けられる。
#   powershell -NoProfile -WindowStyle Hidden -File scripts\conf\run_conf_eval.ps1 -Machine A -Plan configs\conf_eval_main_A.txt [-Workers 3] [-Python <python.exe>]
# 計画のファイルには、conf_eval.py のコマンドの引数を 1 行に 1 つずつ書く（--shard は書かない）。空行と # で始まる行は飛ばす。
# 作業者 i は、すべての行を --shard i/Workers を付けて順に実行する。conf_eval.py は meta の json がある試行を飛ばすので、
# もう一度起動すると止まったところから続ける。今の行の後で止めるときは outputs\conf\STOP_EVAL を作る。
# outputs\conf\eval_run_<Machine>.log の最後に "ALL DONE exit=<code>" を書く。
param([Parameter(Mandatory = $true)][string]$Machine, [Parameter(Mandatory = $true)][string]$Plan, [int]$Workers = 3,
      [string]$Python = '', [int]$Worker = -1)
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$stop = Join-Path $root 'outputs\conf\STOP_EVAL'
New-Item -ItemType Directory -Force (Join-Path $root 'outputs\conf') | Out-Null
if (-not $Python) { $Python = Join-Path $root '.venv\Scripts\python.exe' } else { $env:PYTHONPATH = "$root\src;$root" }
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
if ($Worker -ge 0) {
    $log = Join-Path $root "outputs\conf\eval_run_${Machine}_w$Worker.log"
    function W($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
    $code = 0
    foreach ($line in (Get-Content $Plan)) {
        $line = $line.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        if (Test-Path $stop) { W "STOP_EVAL found; not starting: $line"; break }
        W "run: $line"
        $argv = @('scripts\conf\conf_eval.py') + ($line -split '\s+') + @('--shard', "$Worker/$Workers")
        & $Python @argv *>> (Join-Path $root "outputs\conf\eval_run_${Machine}_w$Worker.out")
        $c = $LASTEXITCODE
        W "end exit=$c"
        if ($c -ne 0) { $code = $c; break }
    }
    W "WORKER DONE exit=$code"
    exit $code
}
$log = Join-Path $root "outputs\conf\eval_run_$Machine.log"
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
L "=== start machine=$Machine plan=$Plan workers=$Workers python=$Python"
$procs = @()
for ($i = 0; $i -lt $Workers; $i++) {
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', $PSCommandPath, '-Machine', $Machine,
           '-Plan', $Plan, '-Workers', $Workers, '-Worker', $i)
    if ($PSBoundParameters.ContainsKey('Python')) { $a += @('-Python', $Python) }
    $procs += Start-Process powershell -ArgumentList $a -WindowStyle Hidden -PassThru
    L "worker $i pid $($procs[-1].Id)"
    Start-Sleep -Seconds 20                                   # 方策の読み込みの時刻をずらす
}
$procs | Wait-Process
$code = 0
foreach ($p in $procs) { if ($p.ExitCode -ne 0) { $code = $p.ExitCode } }
L "ALL DONE exit=$code"
