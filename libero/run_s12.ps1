# 評価用の 2 設定 R44b5 と E20b5 のフルロールアウトを、基準ロールアウトと同じシードで実行する（計算機 A・B のどちらでも）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_s12.ps1 -Machine A|B -Jobs pi05:7000|sv:4000 [-Pilot] [-DryRun] [-EnvRoot <LIBERO の環境>] [-LibB <B の記録の置き場所>]
# 解析は scripts\conf\s12_analysis.py。R44b5 ＝ 並進・回転の次元だけ範囲 44（β=5）、グリッパは推論遅延の区間だけ。
#   E20b5 ＝ 範囲 20・指数減衰・β=5。どちらも branch_libero.py の LEVELS の設定。
# 1 つの仕事 ＝ 1 つの方策 × 1 つのシードで、2 段を実行する:
#   (1) copy    : 記録したガイダンスなしの基準ロールアウト（2,000 試行）を <out>\front に写す（robocopy。ファイルの数とバイト数を照らす）。
#                 写し元のフォルダには書かない。
#   (2) through : branch_libero.py --front-from-disk --levels= --through-levels R44b5,E20b5 -> <out>\R44b5_T0、E20b5_T0
#                 （同じシード・同じ初期雑音。最初の推論には前チャンクがないので、ガイダンスは 2 回目の推論から働く）
# 実行に使う branch_libero.py・pi05_lowmem.py・rtc_guided.py の SHA256 を全体のログに書く。
# 基準ロールアウトはこの計算機で実行したものに限る（run_header の tag）。pi05:7000 は A、sv:4000 は B。
# 写し元: A -> <リポジトリ>\outputs\libero\(s4_pi05_<seed> | s8_sv_<seed>)、B -> <LibB>\(同じ名前)。
# 出力: <lib>\s12_<方策>_<seed>。ログ: <out>\s12_job.log、<out>\s12_through.log。全体のログ <lib>\s12_queue_<machine>.log、
#   最後の行 "ALL DONE exit=<rc>"。
# -Pilot: 確かめの試しの実行。シード 1000（どの解析にも使わない）、libero_10 の課題 6、初期状態 0〜3、写し元は
#   s9pilot_<方策>_1000（run_s9.ps1 -Pilot の基準ロールアウト）、設定は R44b5,E20b5 -> s12pilot_<方策>_1000、
#   全体のログ s12pilot_queue_<machine>.log。確かめは s12_pilot_check.py。
# 始める前に毎回、GPU が空くまで待つ。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗した段は最大 6 回まで起動し直す。
# 止めるときは、実行中の仕事の <out> に STOP を作る（その段と、後の仕事を止める）。もう一度始める前に消す。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。-LibB: 計算機 B で記録を置くフォルダ。
param([Parameter(Mandatory = $true)][ValidateSet('A', 'B')][string]$Machine,
      [Parameter(Mandatory = $true)][string[]]$Jobs, [switch]$Pilot, [switch]$DryRun,
      [string]$EnvRoot = 'C:\PAI\libero_env', [string]$LibB = 'C:\PAI\s4_out')
$ErrorActionPreference = 'Continue'
$through = 'R44b5,E20b5'
$nFront = 2000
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
$allowed = @{ pi05 = @(7000); sv = @(4000) }
$scope = @('--init', '0-49')
if ($Pilot) {
    $through = 'R44b5,E20b5'
    $nFront = 4
    $allowed = @{ pi05 = @(1000); sv = @(1000) }
    $scope = @('--suites', 'libero_10', '--tasks', '6', '--init', '0-3')
}
$qlog = Join-Path $lib "s12_queue_$Machine.log"
# 試しの実行は別のログに書く（その "ALL DONE" が本来の実行の終わりに見えないように）
if ($Pilot) { $qlog = Join-Path $lib "s12pilot_queue_$Machine.log" }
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
function Dir-Stat($p) {
    $f = @(Get-ChildItem $p -File -ErrorAction SilentlyContinue)
    return @{ n = $f.Count; bytes = [int64](($f | Measure-Object Length -Sum).Sum); json = @($f | Where-Object { $_.Extension -eq '.json' }).Count }
}
$Jobs = @($Jobs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
foreach ($j in $Jobs) {
    if ($j -notmatch '^(pi05|sv):\d{4}$') { throw "bad job '$j' (want <pi05|sv>:<seed>)" }
    $m, $s = $j -split ':'
    if ([int]$s -notin $allowed[$m]) { throw "seed $s is not an S12 seed for $m (allowed: $($allowed[$m] -join ','))" }
}
if (-not (Test-Path (Join-Path $code 'libero\branch_libero.py'))) { throw "missing $code\libero\branch_libero.py" }
Q "=== S12 queue start on $Machine (pid $PID) pilot=$([bool]$Pilot) jobs=$($Jobs -join ',') through=$through scope=$($scope -join ' ')"
foreach ($f in 'libero\branch_libero.py', 'libero\pi05_lowmem.py', 'src\recovla\policy\rtc_guided.py') {
    Q "sha256 $f $((Get-FileHash -Algorithm SHA256 (Join-Path $code $f)).Hash.ToLower())"
}
$worst = 0
foreach ($j in $Jobs) {
    $model, $seed = $j -split ':'
    if ($Pilot) {
        $src = Join-Path $lib "s9pilot_${model}_$seed"
        $out = Join-Path $lib "s12pilot_${model}_$seed"
    } else {
        $src = Join-Path $lib $(if ($model -eq 'pi05') { "s4_pi05_$seed" } else { "s8_sv_$seed" })
        $out = Join-Path $lib "s12_${model}_$seed"
    }
    $extra = @()
    if ($model -eq 'pi05') { $extra = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem') }
    $argv = @('--out', $out, '--front-from-disk', '--levels=', '--through-levels', $through) + $scope + @('--seed', $seed, '--d', '4', '--s', '6', '--tag', $Machine) + $extra
    $ss = Dir-Stat (Join-Path $src 'front')
    $hdr = Join-Path $src 'run_header_before_s8.json'
    if (-not (Test-Path $hdr)) { $hdr = Join-Path $src 'run_header.json' }
    if ($ss.json -ne $nFront) { Q "job $j : source front has $($ss.json)/$nFront trials ($src) -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    if (-not (Test-Path $hdr)) { Q "job $j : no run_header in $src -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    $tag = (Get-Content $hdr -Raw | ConvertFrom-Json).tag
    if ($tag -ne $Machine) { Q "job $j : first half was run with tag '$tag', not on this machine -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    if ($DryRun) {
        Q "job $j : ok (source $src, front $($ss.json) trials / $($ss.n) files / $($ss.bytes) B, tag $tag) -> $out (STOP present: $(Test-Path (Join-Path $out 'STOP')))"
        Q "  s12_through: $py -I -u $code\libero\branch_libero.py $($argv -join ' ')"
        continue
    }
    New-Item -ItemType Directory -Force $out | Out-Null
    $log = Join-Path $out 's12_job.log'
    $rc = 0
    $df = Join-Path $out 'front'
    $ds = Dir-Stat $df
    if ($ds.n -ne $ss.n -or $ds.bytes -ne $ss.bytes) {
        $null = robocopy (Join-Path $src 'front') $df /E /COPY:DAT /R:2 /W:5 /NFL /NDL /NJH /NJS /NP
        $ds = Dir-Stat $df
    }
    "$(Get-Date -Format s) front copy: source $($ss.n) files $($ss.bytes) B, copy $($ds.n) files $($ds.bytes) B" | Out-File -Append -Encoding utf8 $log
    if ($ds.n -ne $ss.n -or $ds.bytes -ne $ss.bytes) { "$(Get-Date -Format s) front copy does not match the source" | Out-File -Append -Encoding utf8 $log; $rc = 5 }
    if ($rc -eq 0) {
        "$(Get-Date -Format s) === s12_through start (pid $PID) job=$j" | Out-File -Append -Encoding utf8 $log
        $starts = 0
        while ($true) {
            if (Test-Path (Join-Path $out 'STOP')) { $rc = 3; break }
            Wait-Gpu "$j s12_through"
            $starts++
            & $py -I -u (Join-Path $code 'libero\branch_libero.py') @argv *>> (Join-Path $out 's12_through.log')
            $rc = $LASTEXITCODE
            "$(Get-Date -Format s) s12_through exit=$rc (start $starts)" | Out-File -Append -Encoding utf8 $log
            if ($rc -eq 0 -or $rc -eq 3) { break }
            if ($starts -ge 6) { break }
            Start-Sleep 60
        }
    }
    if ($rc -eq 0) {
        foreach ($lv in ($through -split ',')) {
            $nt = @(Get-ChildItem (Join-Path $out "${lv}_T0") -Filter *.json -ErrorAction SilentlyContinue).Count
            if ($nt -ne $nFront) { "$(Get-Date -Format s) ${lv}_T0 has $nt/$nFront trials" | Out-File -Append -Encoding utf8 $log; $rc = 5 }
        }
    }
    Q "job $j exit=$rc"
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
