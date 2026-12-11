# 把持後停止の試みからの分岐ロールアウトを、方策とシードの組ごとに順に実行する（計算機 A・B のどちらでも）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_s9.ps1 -Machine A|B -Jobs pi05:9000,sv:5000,... [-Pilot] [-DryRun] [-EnvRoot <LIBERO の環境>] [-LibB <B の記録の置き場所>]
# 1 つの仕事 ＝ 1 つの方策 × 1 つのシードで、同じ出力のフォルダに 3 段を実行する:
#   (1) front : ガイダンスなしの基準ロールアウト。libero_10 の課題 0,3,4,6,7,8,9 × 初期状態 0〜49（350 試行） -> <out>\front
#   (2) stems : make_stems_held.py が、把持後停止で分岐点 B1 のある試行を書き出す（failure.result と branch_points だけを読み、
#               成否は読まない）                                                                        -> <out>\stems_held.txt
#   (3) arms  : その試行だけで B1 からの分岐ロールアウト：--front-from-disk --stems-file --levels <9 設定> --check-naive --shadow
#               E44b5、ZEROSb5、E10b5、E20b5、E30b5、E44b1、E10Lb10、H44b5、R44b5 とガイダンスなしのまま（naive_B1） -> <out>\<設定>_B1
# 環境の種 ＝ シード ＋ 初期状態なので、1000 刻みのシードは重ならない。pi05 は 9000〜17000、sv は 5000〜9000（1000 刻み）。
#   計算機 A は pi05 9000〜13000 と sv 5000・6000、計算機 B は pi05 14000〜17000 と sv 7000〜9000 を実行した。
# -Pilot: 確かめの試しの実行。シード 1000（どの解析にも使わない）、libero_10 の課題 6、初期状態 0〜3。分岐ロールアウトは
#   把持後停止に限らず B1 のある試行すべてで実行する。出力は s9pilot_<方策>_1000。成否は確かめに使わない（s9_pilot_check.py）。
# 出力: A -> <リポジトリ>\outputs\libero\s9_<方策>_<シード>、B -> <LibB>\s9_<方策>_<シード>。
# ログ: <out>\s9_job.log、<out>\s9_front.log・s9_stems.log・s9_arms.log。全体のログ <lib>\s9_queue_<machine>.log、最後の行
#   "ALL DONE exit=<rc>"。始める前に毎回、GPU が空くまで待つ。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗した段は最大 6 回まで起動し直す。
# 止めるときは、実行中の仕事のフォルダに STOP を作る（その段と、後の仕事を止める）。もう一度始める前に消す。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。-LibB: 計算機 B で記録を置くフォルダ。
param([Parameter(Mandatory = $true)][ValidateSet('A', 'B')][string]$Machine,
      [Parameter(Mandatory = $true)][string[]]$Jobs, [switch]$Pilot, [switch]$DryRun,
      [string]$EnvRoot = 'C:\PAI\libero_env', [string]$LibB = 'C:\PAI\s4_out')
$ErrorActionPreference = 'Continue'
$levels = 'E44b5,ZEROSb5,E10b5,E20b5,E30b5,E44b1,E10Lb10,H44b5,R44b5'
$suites = 'libero_10'
$tasks = '0,3,4,6,7,8,9'
$init = '0-49'
$nFront = 350
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
if ($Machine -eq 'A') {
    $code = Split-Path -Parent $PSScriptRoot
    $lib = Join-Path $code 'outputs\libero'
    $pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
} else {
    $code = Join-Path $EnvRoot 'code_s8'
    $lib = $LibB
    $pol = Join-Path $EnvRoot 'models_s4\pi05_libero_finetuned_v044_7152f13'
}
$stemsPy = Join-Path $here 'make_stems_held.py'
$allowed = @{ pi05 = @(9000..17000 | Where-Object { $_ % 1000 -eq 0 }); sv = @(5000..9000 | Where-Object { $_ % 1000 -eq 0 }) }
if ($Pilot) {
    $tasks = '6'
    $init = '0-3'
    $nFront = 4
    $allowed = @{ pi05 = @(1000); sv = @(1000) }
}
$qlog = Join-Path $lib "s9_queue_$Machine.log"
# 試しの実行は別のログに書く（その "ALL DONE" が本来の実行の終わりに見えないように）
if ($Pilot) { $qlog = Join-Path $lib "s9pilot_queue_$Machine.log" }
function Q($m) { if ($DryRun) { "DRYRUN $m" } else { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $qlog } }
function Wait-Gpu($why) {
    # 何もしていないときの使用は 2 GB 未満。π0.5 は約 14〜16 GB 使う
    $n = 0
    while ($true) {
        $used = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
        if ($used -lt 3000) { return }
        if ($n % 5 -eq 0) { Q "GPU busy ($used MiB used) -> waiting before $why" }
        $n++
        Start-Sleep 120
    }
}
function Run-Step($name, $argv, $work, $log, $job) {
    "$(Get-Date -Format s) === $name start (pid $PID) job=$job" | Out-File -Append -Encoding utf8 $log
    $starts = 0
    $rc = 0
    while ($true) {
        if (Test-Path (Join-Path $work 'STOP')) { return 3 }
        Wait-Gpu "$job $name"
        $starts++
        & $py -I -u (Join-Path $code 'libero\branch_libero.py') @argv *>> (Join-Path $work "$name.log")
        $rc = $LASTEXITCODE
        "$(Get-Date -Format s) $name exit=$rc (start $starts)" | Out-File -Append -Encoding utf8 $log
        if ($rc -eq 0 -or $rc -eq 3) { return $rc }
        if ($starts -ge 6) { return $rc }
        Start-Sleep 60
    }
}
$Jobs = @($Jobs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
foreach ($j in $Jobs) {
    if ($j -notmatch '^(pi05|sv):\d{4,5}$') { throw "bad job '$j' (want <pi05|sv>:<seed>)" }
    $m, $s = $j -split ':'
    if ([int]$s -notin $allowed[$m]) { throw "seed $s is not an S9 seed for $m (allowed: $($allowed[$m] -join ','))" }
}
if (-not (Test-Path $stemsPy)) { throw "missing $stemsPy" }
if (-not (Test-Path (Join-Path $code 'libero\branch_libero.py'))) { throw "missing $code\libero\branch_libero.py" }
Q "=== S9 queue start on $Machine (pid $PID) pilot=$([bool]$Pilot) jobs=$($Jobs -join ',') levels=$levels suites=$suites tasks=$tasks init=$init"
foreach ($f in 'libero\branch_libero.py', 'libero\pi05_lowmem.py', 'src\recovla\policy\rtc_guided.py') {
    Q "sha256 $f $((Get-FileHash -Algorithm SHA256 (Join-Path $code $f)).Hash.ToLower())"
}
Q "sha256 make_stems_held.py $((Get-FileHash -Algorithm SHA256 $stemsPy).Hash.ToLower())"
$worst = 0
foreach ($j in $Jobs) {
    $model, $seed = $j -split ':'
    $name = "s9_${model}_$seed"
    if ($Pilot) { $name = "s9pilot_${model}_$seed" }
    $out = Join-Path $lib $name
    $extra = @()
    if ($model -eq 'pi05') { $extra = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem') }
    $common = @('--suites', $suites, '--tasks', $tasks, '--init', $init, '--seed', $seed, '--d', '4', '--s', '6', '--tag', $Machine) + $extra
    $stems = Join-Path $out 'stems_held.txt'
    $frontArgs = @('--out', $out, '--levels=') + $common
    $armArgs = @('--out', $out, '--front-from-disk', '--levels', $levels, '--check-naive', '--shadow') + $common
    if (-not $Pilot) { $armArgs = @('--stems-file', $stems) + $armArgs }
    if ($DryRun) {
        Q "job $j -> $out (STOP present: $(Test-Path (Join-Path $out 'STOP')))"
        Q "  s9_front: $py -I -u $code\libero\branch_libero.py $($frontArgs -join ' ')"
        Q "  s9_stems: $py -I $stemsPy --front $out\front --out $stems"
        Q "  s9_arms : $py -I -u $code\libero\branch_libero.py $($armArgs -join ' ')"
        continue
    }
    New-Item -ItemType Directory -Force $out | Out-Null
    $hdr = Join-Path $out 'run_header.json'
    if (Test-Path $hdr) {
        $tag = (Get-Content $hdr -Raw | ConvertFrom-Json).tag
        if ($tag -ne $Machine) { Q "job $j : $out was started with tag '$tag', not on this machine -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    }
    $log = Join-Path $out 's9_job.log'
    $rc = Run-Step 's9_front' $frontArgs $out $log $j
    $nf = @(Get-ChildItem (Join-Path $out 'front') -Filter *.json -ErrorAction SilentlyContinue).Count
    if ($rc -eq 0 -and $nf -ne $nFront) { "$(Get-Date -Format s) front has $nf/$nFront trials" | Out-File -Append -Encoding utf8 $log; $rc = 5 }
    if ($rc -eq 0) {
        & $py -I $stemsPy --front (Join-Path $out 'front') --out $stems *>> (Join-Path $out 's9_stems.log')
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $stems)) { $rc = 5; "$(Get-Date -Format s) stems list failed" | Out-File -Append -Encoding utf8 $log }
        else { "$(Get-Date -Format s) stems: $(@(Get-Content $stems | Where-Object { $_.Trim() }).Count) grasp-stall trials with B1" | Out-File -Append -Encoding utf8 $log }
    }
    if ($rc -eq 0) { $rc = Run-Step 's9_arms' $armArgs $out $log $j }
    Q "job $j exit=$rc"
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
