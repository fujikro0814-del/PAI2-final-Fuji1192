# ガイダンスなしの記録の再生：記録した試行の途中の推論で、15 候補の設定のガイダンス付きとガイダンスなしのチャンクを作り直して保存する。
# 試行の成否は読まない。集計は scripts\conf\m1_analysis.py（実行区間の追従度と記録による境界の比）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_m1.ps1 [-WaitS12] [-PilotOnly] [-DryRun] [-EnvRoot <LIBERO の環境>]
# 計算機 A だけで実行する（再生する記録を A で実行したため）：π0.5 のシード 7000（基準ロールアウトと各設定のフルロールアウト）と
# SmolVLA のシード 3000（基準ロールアウト）。再生する試行の一覧は outputs\libero\m1_stems.json（scripts\conf\make_m1_stems.py が作る）。
# 段:
#   0) -WaitS12: outputs\libero\s12_queue_A.log が "ALL DONE" で終わり、GPU が空くまで待つ（π0.5 のプロセスは同時に 1 つ）。
#   1) pilot  : 1 試行ずつ、12 回に 1 回の推論で、open の π0.5、closed の π0.5 E44b1、open の SmolVLA を実行し、再生が記録と同じ経過を
#               たどることと、closed のガイダンス付きのチャンクが記録と同じことを確かめる。
#   2) main   : open の π0.5 7000（15 設定）、closed の π0.5 7000（8 設定、設定ごとに 1 フォルダ）、open の SmolVLA 3000（15 設定）。
#   open ＝ ガイダンスなしの基準ロールアウトの再生、closed ＝ その設定のフルロールアウトの記録の再生（3 回に 1 回の推論で測る）。
# 出力: outputs\libero\m1_open_pi05_7000、m1_closed_pi05_7000_<設定>、m1_open_sv_3000（試しは m1pilot_*）。
# 全体のログ: outputs\libero\m1_queue_A.log、最後の行 "ALL DONE exit=<rc>"。済んだ試行は飛ばすので、もう一度起動すると続きから実行する。
# 止めるときは outputs\libero\m1_STOP（仕事の間で見る）か <out>\STOP（試行の間で見る）を作る。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([switch]$WaitS12, [switch]$PilotOnly, [switch]$DryRun, [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$code = Split-Path -Parent $PSScriptRoot
$lib = Join-Path $code 'outputs\libero'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
$stems = Join-Path $lib 'm1_stems.json'
$conds = 'ZEROSb5,E10b5,E20b5,E30b5,E10Lb10,E44b1,E44b5,H44b5,R44b5,E06b5,E08b5,E12b5,E14b5,E10Lb5,E10b10'
$closedSrc = [ordered]@{ ZEROSb5 = 's4_pi05_7000'; E44b5 = 's4_pi05_7000'; E10Lb10 = 's4_pi05_7000'; E10b5 = 's10_pi05_7000';
                         E44b1 = 's11_pi05_7000'; H44b5 = 's11_pi05_7000'; E20b5 = 's12_pi05_7000'; R44b5 = 's12_pi05_7000' }
$piArgs = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem')
$qlog = Join-Path $lib 'm1_queue_A.log'
function Q($m) { if ($DryRun) { Write-Host "DRYRUN $m" } else { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $qlog } }
function Gpu-Used { return [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()) }
function Wait-Gpu($why) {
    $n = 0
    while ($true) {
        $used = Gpu-Used
        if ($used -lt 3000) { return }
        if ($n % 5 -eq 0) { Q "GPU busy ($used MiB used) -> waiting before $why" }
        $n++
        Start-Sleep 120
    }
}
function Run-Job($name, $out, $argv) {
    if (Test-Path (Join-Path $lib 'm1_STOP')) { Q "m1_STOP present -> stop before $name"; return 3 }
    if ($DryRun) { Q "job $name : $py -I -u $code\libero\adherence_sample.py $($argv -join ' ')"; return 0 }
    New-Item -ItemType Directory -Force $out | Out-Null
    $rc = 1
    for ($starts = 1; $starts -le 4; $starts++) {
        if (Test-Path (Join-Path $out 'STOP')) { $rc = 3; break }
        Wait-Gpu $name
        Q "job $name start $starts"
        & $py -I -u (Join-Path $code 'libero\adherence_sample.py') @argv *>> (Join-Path $out 'm1_job.log')
        $rc = $LASTEXITCODE
        Q "job $name exit=$rc (start $starts)"
        if ($rc -eq 0 -or $rc -eq 3) { break }
        Start-Sleep 60
    }
    return $rc
}

Q "=== M1 queue start (pid $PID) waitS12=$([bool]$WaitS12) pilotOnly=$([bool]$PilotOnly)"
foreach ($f in 'libero\branch_libero.py', 'libero\pi05_lowmem.py', 'src\recovla\policy\rtc_guided.py', 'libero\adherence_sample.py', 'scripts\conf\m1_analysis.py') {
    Q "sha256 $f $((Get-FileHash -Algorithm SHA256 (Join-Path $code $f)).Hash.ToLower())"
}
if (-not (Test-Path $stems)) { Q "missing $stems"; Q 'ALL DONE exit=2'; exit 2 }
if ($WaitS12 -and -not $DryRun) {
    $s12 = Join-Path $lib 's12_queue_A.log'
    $n = 0
    while ($true) {
        $tail = @(Get-Content $s12 -Tail 1 -ErrorAction SilentlyContinue)
        $busy = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'branch_libero\.py' }).Count
        if ($tail.Count -and $tail[0] -match 'ALL DONE' -and $busy -eq 0) { break }
        if ($n % 15 -eq 0) { Q "waiting for S12 on A (last line: $($tail -join ''))" }
        $n++
        Start-Sleep 120
    }
    Q "S12 on A finished: $((Get-Content $s12 -Tail 1))"
}

# ---- 1) 試し（pilot）
$worst = 0
$p1 = Join-Path $lib 'm1pilot_open_pi05_7000'
$p2 = Join-Path $lib 'm1pilot_closed_pi05_7000_E44b1'
$p3 = Join-Path $lib 'm1pilot_open_sv_3000'
$rc = [int](Run-Job 'pilot open pi05' $p1 (@('--mode', 'open', '--src', (Join-Path $lib 's4_pi05_7000'), '--out', $p1, '--stems-json', $stems, '--conds', 'E44b5,ZEROSb5,H44b5', '--every', '12', '--limit', '1') + $piArgs) | Select-Object -Last 1)
$worst = [Math]::Max($worst, $rc)
if ($rc -eq 0) {
    $rc = [int](Run-Job 'pilot closed pi05 E44b1' $p2 (@('--mode', 'closed', '--src', (Join-Path $lib 's11_pi05_7000'), '--level', 'E44b1', '--out', $p2, '--stems-json', $stems, '--every', '12', '--limit', '1') + $piArgs) | Select-Object -Last 1)
    $worst = [Math]::Max($worst, $rc)
}
if ($rc -eq 0) {
    $rc = [int](Run-Job 'pilot open sv' $p3 @('--mode', 'open', '--src', (Join-Path $lib 's8_sv_3000'), '--out', $p3, '--stems-json', $stems, '--conds', 'E44b5,ZEROSb5,H44b5', '--every', '12', '--limit', '1') | Select-Object -Last 1)
    $worst = [Math]::Max($worst, $rc)
}
if ($rc -eq 0 -and -not $DryRun) {
    $chk = & $py -I -c @"
import json, glob, os
bad = []
for d in [r'$p1', r'$p2', r'$p3']:
    js = [f for f in glob.glob(os.path.join(d, '*.json')) if not f.endswith('m1_header.json')]
    if not js: bad.append(d + ' no trial'); continue
    for f in js:
        m = json.load(open(f, encoding='utf-8'))
        if not m.get('n_points'): bad.append(f + ' no points')
        if not m.get('replay_identical_eef'): bad.append(f + ' replay differs')
        if m['mode'] == 'closed' and (m.get('repro_maxabs') is None or m['repro_maxabs'] > 1e-3): bad.append(f + ' closed g != record (%s)' % m.get('repro_maxabs'))
print('PILOT OK' if not bad else 'PILOT BAD ' + ' | '.join(bad))
"@
    Q "pilot check: $chk"
    if ($chk -notmatch 'PILOT OK') { $worst = 6 }
}
if ($PilotOnly -or $worst -ne 0) { Q "ALL DONE exit=$worst"; exit $worst }

# ---- 2) 本体（main）
$jobs = @()
$jobs += , @('open pi05 7000', (Join-Path $lib 'm1_open_pi05_7000'), (@('--mode', 'open', '--src', (Join-Path $lib 's4_pi05_7000'), '--conds', $conds) + $piArgs))
foreach ($lv in $closedSrc.Keys) {
    $jobs += , @("closed pi05 7000 $lv", (Join-Path $lib "m1_closed_pi05_7000_$lv"), (@('--mode', 'closed', '--src', (Join-Path $lib $closedSrc[$lv]), '--level', $lv) + $piArgs))
}
$jobs += , @('open sv 3000', (Join-Path $lib 'm1_open_sv_3000'), @('--mode', 'open', '--src', (Join-Path $lib 's8_sv_3000'), '--conds', $conds))
foreach ($jb in $jobs) {
    $name, $out, $a = $jb
    $argv = @($a) + @('--out', $out, '--stems-json', $stems, '--every', '3')
    $rc = [int](Run-Job $name $out $argv | Select-Object -Last 1)
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
