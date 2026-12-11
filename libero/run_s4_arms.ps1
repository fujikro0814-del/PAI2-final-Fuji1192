# π0.5 の分岐ロールアウト（E44b5・ZEROSb5 など）を、記録した基準ロールアウトから実行する。複数のシードを順に実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File libero\run_s4_arms.ps1 -Seeds 3000,5000 [-WaitLog <実行中の基準ロールアウトの job.log>] [-EnvRoot <LIBERO の環境>]
# シードごとに（その基準ロールアウトを実行した計算機で）次の 2 段を実行する（GPU に π0.5 は 1 つ）:
#   (1) --front-from-disk --levels E44b5,ZEROSb5 --bo-levels E44b5 --check-naive --shadow
#       分岐点 B1 から E44b5・ZEROSb5・ガイダンスなしのまま（naive_B1）、運搬中の落下の分岐点 BO から E44b5
#   (2) --s6-src <同じフォルダ> --s6-a-dir E44b5_B1 --levels E44b5 --s6-arms Ze
#       E44b5 の分岐ロールアウトを、閉じ始めから 1.0 s 後の最初の推論で ZEROSb5 に切り替える条件（E44b5_S6Ze）
# -WaitLog: そのログに "ALL DONE" が出るまで待ってから始める（別のシードの基準ロールアウトが GPU を使っている間）。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗した段は最大 6 回まで起動し直す。
# シードごとのログ outputs\libero\s4_pi05_<Seed>\arms_job.log、全体のログ outputs\libero\s4_arms_queue.log（最後の行 "ALL DONE exit=<rc>"）。
# 止めるときは outputs\libero\s4_pi05_<Seed>\STOP を作る（実行中の段と、後のシードを止める）。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([Parameter(Mandatory = $true)][string[]]$Seeds, [string]$WaitLog = '', [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
$qlog = Join-Path $root 'outputs\libero\s4_arms_queue.log'
function Q($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $qlog }
$Seeds = @($Seeds | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
foreach ($s in $Seeds) { if ($s -notin '3000', '4000', '5000', '6000', '7000') { throw "bad seed $s" } }
Q "=== S4 arms queue start (pid $PID) seeds=$($Seeds -join ',') wait=$WaitLog"
if ($WaitLog) {
    while ($true) {
        if ((Test-Path $WaitLog) -and ((Get-Content $WaitLog -Tail 3) -match 'ALL DONE')) { break }
        Start-Sleep 120
    }
    Q "wait log done: $WaitLog"
}
$worst = 0
foreach ($Seed in $Seeds) {
    $out = Join-Path $root "outputs\libero\s4_pi05_$Seed"
    $log = Join-Path $out 'arms_job.log'
    if (-not (Test-Path (Join-Path $out 'front'))) { Q "seed $Seed has no front -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    $common = @('--init', '0-49', '--seed', $Seed, '--d', '4', '--s', '6', '--tag', 'A', '--policy', $pol,
                '--rename-map', 'none', '--no-compile', '--pi05-lowmem')
    $steps = @(
        @{ name = 'arms1'; args = @('--out', $out, '--front-from-disk', '--levels', 'E44b5,ZEROSb5', '--bo-levels', 'E44b5', '--check-naive', '--shadow') },
        @{ name = 'arms2_Ze'; args = @('--out', $out, '--s6-src', $out, '--s6-a-dir', 'E44b5_B1', '--levels', 'E44b5', '--s6-arms', 'Ze') }
    )
    $rc = 0
    foreach ($st in $steps) {
        "$(Get-Date -Format s) === $($st.name) start (pid $PID) seed=$Seed" | Out-File -Append -Encoding utf8 $log
        $starts = 0
        while ($true) {
            if (Test-Path (Join-Path $out 'STOP')) { $rc = 3; break }
            $starts++
            & $py -I -u (Join-Path $root 'libero\branch_libero.py') @($st.args + $common) *>> (Join-Path $out "$($st.name).log")
            $rc = $LASTEXITCODE
            "$(Get-Date -Format s) $($st.name) exit=$rc (start $starts)" | Out-File -Append -Encoding utf8 $log
            if ($rc -eq 0 -or $rc -eq 3) { break }
            if ($starts -ge 6) { break }
            Start-Sleep 60
        }
        if ($rc -ne 0) { break }
    }
    Q "seed $Seed arms exit=$rc"
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
