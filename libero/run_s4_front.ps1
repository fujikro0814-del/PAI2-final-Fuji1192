# π0.5 の基準ロールアウト（ガイダンスなし、2,000 試行）を 1 つのシードで実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File libero\run_s4_front.ps1 -Seed 3000|4000|5000|6000|7000 [-EnvRoot <LIBERO の環境>]
# 4 スイート × 課題 0〜9 × 初期状態 0〜49（2,000 試行）、d=4・s=6。記録は outputs\libero\s4_pi05_<Seed>\front。
# 分岐ロールアウトは、この記録から --front-from-disk で後から実行する（基準ロールアウトを実行し直さない）。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗したら最大 6 回まで起動し直す。
# ログの最後の行は "ALL DONE exit=<rc>"。止めるときは outputs\libero\s4_pi05_<Seed>\STOP を作る。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([Parameter(Mandatory = $true)][ValidateSet('3000', '4000', '5000', '6000', '7000')][string]$Seed,
      [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
$out = Join-Path $root "outputs\libero\s4_pi05_$Seed"
$log = Join-Path $out 'job.log'
New-Item -ItemType Directory -Force $out | Out-Null
function L($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }
L "=== S4 front job start (pid $PID) seed=$Seed"
$starts = 0
$rc = 0
while ($true) {
    if (Test-Path (Join-Path $out 'STOP')) { L 'STOP file -> stopped'; L 'ALL DONE exit=3'; exit 3 }
    $starts++
    & $py -I -u (Join-Path $root 'libero\branch_libero.py') --out $out --init 0-49 --seed $Seed --d 4 --s 6 '--levels=' `
        --tag A --policy $pol --rename-map none --no-compile --pi05-lowmem *>> (Join-Path $out 'branch.log')
    $rc = $LASTEXITCODE
    L "branch exit=$rc (start $starts)"
    if ($rc -eq 0 -or $rc -eq 3) { break }
    if ($starts -ge 6) { break }
    Start-Sleep 60
}
L "ALL DONE exit=$rc"
exit $rc
