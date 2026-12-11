# この計算機で別の評価の計画が終わったら、次の評価の計画を始める。
#   powershell -NoProfile -WindowStyle Hidden -File scripts\conf\chain_conf_eval.ps1 -After A1 -Machine A2 -Plan configs\conf_eval_main_A.txt
# outputs\conf\eval_run_<After>.log が "ALL DONE exit=0" で終わるまで待ち（ほかの終了コードなら何も始めずに止まる）、
# そのあと scripts\conf\run_conf_eval.ps1 -Machine <Machine> を、窓を出さずに切り離して起動する。outputs\conf\STOP_EVAL があっても待つのをやめる。
# -AfterLog: 代わりにこのログを待つ（例 outputs\conf\train_run_Bhv2.log。これも "ALL DONE exit=" で終わる）。
# -Python: run_conf_eval.ps1 にそのまま渡す（別の計算機で別の venv の python を使うとき）。
param([Parameter(Mandatory = $true)][string]$After, [Parameter(Mandatory = $true)][string]$Machine,
      [Parameter(Mandatory = $true)][string]$Plan, [int]$Workers = 3, [int]$PollS = 120, [string]$AfterLog = '', [string]$Python = '')
$root = Split-Path (Split-Path $PSScriptRoot)
$conf = Join-Path $root 'outputs\conf'
$log = Join-Path $conf "chain_$Machine.log"
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
L "wait for $After, then $Machine $Plan"
$wait = if ($AfterLog) { Join-Path $root $AfterLog } else { Join-Path $conf "eval_run_$After.log" }
while ($true) {
    if (Test-Path (Join-Path $conf 'STOP_EVAL')) { L "STOP_EVAL found; nothing started"; exit 1 }
    $hit = if (Test-Path $wait) { Select-String -Path $wait -Pattern 'ALL DONE exit=(\S+)' | Select-Object -Last 1 } else { $null }
    if ($hit) {
        $code = $hit.Matches[0].Groups[1].Value
        if ($code -ne '0') { L "$After ended with exit=$code; nothing started"; exit 2 }
        break
    }
    Start-Sleep $PollS
}
$cmd = "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $root\scripts\conf\run_conf_eval.ps1 -Machine $Machine -Plan $Plan -Workers $Workers"
if ($Python) { $cmd += " -Python $Python" }
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root; ProcessStartupInformation = $si }
L "started $Machine pid $($r.ProcessId) rv $($r.ReturnValue)"
