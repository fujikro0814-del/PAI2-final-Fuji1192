# この計算機のあるログに "ALL DONE exit=0" が出たら、別の操作課題の学習を始める。
#   powershell -NoProfile -WindowStyle Hidden -File scripts\conf\chain_conf_train.ps1 -AfterLog outputs\conf\eval_run_Aspeed.log -Machine Ahv2s3 -Runs R1003,N1003 -Data hover2
# ログがほかの終了コードで終わったら、何も始めずに止まる。outputs\conf\STOP_TRAIN があっても待つのをやめる。
# そのあと scripts\conf\run_conf_train.ps1 を、窓を出さずに切り離して起動する（ログは outputs\conf\train_run_<Machine>.log）。
param([Parameter(Mandatory = $true)][string]$AfterLog, [Parameter(Mandatory = $true)][string]$Machine,
      [Parameter(Mandatory = $true)][string]$Runs, [string]$Data = 'base', [string]$Python = '', [int]$PollS = 120)
$root = Split-Path (Split-Path $PSScriptRoot)
$conf = Join-Path $root 'outputs\conf'
$log = Join-Path $conf "chain_train_$Machine.log"
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
L "wait for $AfterLog, then train $Machine $Runs data=$Data"
$wait = Join-Path $root $AfterLog
while ($true) {
    if (Test-Path (Join-Path $conf 'STOP_TRAIN')) { L "STOP_TRAIN found; nothing started"; exit 1 }
    $hit = if (Test-Path $wait) { Select-String -Path $wait -Pattern 'ALL DONE exit=(\S+)' | Select-Object -Last 1 } else { $null }
    if ($hit) {
        $code = $hit.Matches[0].Groups[1].Value
        if ($code -ne '0') { L "$AfterLog ended with exit=$code; nothing started"; exit 2 }
        break
    }
    Start-Sleep $PollS
}
$cmd = "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $root\scripts\conf\run_conf_train.ps1 -Machine $Machine -Runs $Runs -Data $Data"
if ($Python) { $cmd += " -Python $Python" }
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root; ProcessStartupInformation = $si }
L "started run_conf_train.ps1 pid $($r.ProcessId) rv $($r.ReturnValue)"
