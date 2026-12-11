# ベクトル・ヤコビアン積での再生：ガイダンスなしの記録を再生し、RTC の原論文のベクトル・ヤコビアン積でガイダンス付きのチャンクを作り直して保存する。
# 試行の成否は読まない。集計は scripts\conf\v1_vjp_analysis.py（J = I の値との比べ）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_v1_vjp.ps1 [-DryRun] [-EnvRoot <LIBERO の環境>]
# 実行するプログラムは libero\adherence_sample_vjp.py（adherence_sample.py を包む）。
# 計算機 A で実行する（再生する記録を A で実行したため）。仕事の順：open の SmolVLA 3000、open の π0.5 7000（どちらも 15 設定、3 回に 1 回の推論）。
# 出力: outputs\libero\m1vjp_open_sv_3000、m1vjp_open_pi05_7000。全体のログ: outputs\libero\m1vjp_queue_A.log、最後の行 "ALL DONE exit=<rc>"。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。止めるときは outputs\libero\m1vjp_STOP（仕事の間）か <out>\STOP（試行の間）を作る。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([switch]$DryRun, [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$code = Split-Path -Parent $PSScriptRoot
$lib = Join-Path $code 'outputs\libero'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
$stems = Join-Path $lib 'm1_stems.json'
$conds = 'ZEROSb5,E10b5,E20b5,E30b5,E10Lb10,E44b1,E44b5,H44b5,R44b5,E06b5,E08b5,E12b5,E14b5,E10Lb5,E10b10'
$piArgs = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem')
$qlog = Join-Path $lib 'm1vjp_queue_A.log'
function Q($m) { if ($DryRun) { Write-Host "DRYRUN $m" } else { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $qlog } }
function Wait-Gpu($why) {
    $n = 0
    while ($true) {
        $used = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
        if ($used -lt 3000) { return }
        if ($n % 5 -eq 0) { Q "GPU busy ($used MiB used) -> waiting before $why" }
        $n++
        Start-Sleep 120
    }
}
Q "=== V1 queue start (pid $PID)"
foreach ($f in 'libero\branch_libero.py', 'libero\adherence_sample.py', 'libero\adherence_sample_vjp.py', 'src\recovla\policy\rtc_guided.py') {
    Q "sha256 $f $((Get-FileHash -Algorithm SHA256 (Join-Path $code $f)).Hash.ToLower())"
}
$jobs = @(
    @('open sv 3000', (Join-Path $lib 'm1vjp_open_sv_3000'), @('--mode', 'open', '--src', (Join-Path $lib 's8_sv_3000'), '--conds', $conds)),
    @('open pi05 7000', (Join-Path $lib 'm1vjp_open_pi05_7000'), (@('--mode', 'open', '--src', (Join-Path $lib 's4_pi05_7000'), '--conds', $conds) + $piArgs))
)
$worst = 0
foreach ($jb in $jobs) {
    $name, $out, $a = $jb
    if (Test-Path (Join-Path $lib 'm1vjp_STOP')) { Q "m1vjp_STOP present -> stop before $name"; $worst = 3; break }
    $argv = @($a) + @('--out', $out, '--stems-json', $stems, '--every', '3')
    if ($DryRun) { Q "job $name : $py -I -u $code\libero\adherence_sample_vjp.py $($argv -join ' ')"; continue }
    New-Item -ItemType Directory -Force $out | Out-Null
    $rc = 1
    for ($starts = 1; $starts -le 4; $starts++) {
        if (Test-Path (Join-Path $out 'STOP')) { $rc = 3; break }
        Wait-Gpu $name
        Q "job $name start $starts"
        & $py -I -u (Join-Path $code 'libero\adherence_sample_vjp.py') @argv *>> (Join-Path $out 'm1_job.log')
        $rc = $LASTEXITCODE
        Q "job $name exit=$rc (start $starts)"
        if ($rc -eq 0 -or $rc -eq 3) { break }
        Start-Sleep 60
    }
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
