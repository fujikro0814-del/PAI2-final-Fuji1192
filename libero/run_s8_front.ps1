# 基準ロールアウト（ガイダンスなし、2,000 試行）を 1 つの方策・1 つのシードで実行する（計算機 A 用）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File libero\run_s8_front.ps1 -Model pi05|sv -Seed <seed> [-EnvRoot <LIBERO の環境>]
# 4 スイート × 課題 0〜9 × 初期状態 0〜49（2,000 試行）、d=4・s=6。基準ロールアウトだけを実行する（run_s4_front.ps1 と同じコマンド）。
#   pi05: pi05_libero_finetuned_v044 -> outputs\libero\s4_pi05_<Seed>   （シード 7000・8000）
#   sv  : smolvla_libero（branch_libero.py の既定の方策） -> outputs\libero\s8_sv_<Seed>   （シード 4000）
# 分岐ロールアウトとフルロールアウトは、後から同じ計算機で run_s8_arms.ps1（--front-from-disk）が実行する。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗したら最大 6 回まで起動し直す。
# <out>\job.log の最後の行は "ALL DONE exit=<rc>"。止めるときは <out>\STOP を作る（次の試行の前で止まる）。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([Parameter(Mandatory = $true)][ValidateSet('pi05', 'sv')][string]$Model,
      [Parameter(Mandatory = $true)][string]$Seed,
      [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$allowed = @{ pi05 = @('7000', '8000'); sv = @('4000') }
if ($Seed -notin $allowed[$Model]) { throw "seed $Seed is not a new S8 seed for $Model (allowed: $($allowed[$Model] -join ','))" }
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
if ($Model -eq 'pi05') {
    $out = Join-Path $root "outputs\libero\s4_pi05_$Seed"
    $extra = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem')
} else {
    $out = Join-Path $root "outputs\libero\s8_sv_$Seed"
    $extra = @()
}
$log = Join-Path $out 'job.log'
New-Item -ItemType Directory -Force $out | Out-Null
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
L "=== S8 front job start on A (pid $PID) model=$Model seed=$Seed"
$starts = 0
$rc = 0
while ($true) {
    if (Test-Path (Join-Path $out 'STOP')) { L 'STOP file -> stopped'; L 'ALL DONE exit=3'; exit 3 }
    $starts++
    & $py -I -u (Join-Path $root 'libero\branch_libero.py') --out $out --init 0-49 --seed $Seed --d 4 --s 6 '--levels=' `
        --tag A @extra *>> (Join-Path $out 'branch.log')
    $rc = $LASTEXITCODE
    L "branch exit=$rc (start $starts)"
    if ($rc -eq 0 -or $rc -eq 3) { break }
    if ($starts -ge 6) { break }
    Start-Sleep 60
}
L "ALL DONE exit=$rc"
exit $rc
