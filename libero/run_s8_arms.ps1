# 記録した基準ロールアウトから、分岐ロールアウト（9 設定）とフルロールアウト（3 設定）を順に実行する（計算機 A 用）。
#   powershell -NoProfile -ExecutionPolicy Bypass -File libero\run_s8_arms.ps1 -Jobs pi05:3000,pi05:5000,sv:3000,pi05:7000,pi05:7000:L2,pi05:7000:T [-WaitLog <実行中の基準ロールアウトの job.log>] [-DryRun] [-EnvRoot <LIBERO の環境>]
# 仕事は 1 つずつ順に実行する（GPU に方策は 1 つ）。仕事は 3 種類:
#   <方策>:<シード>      分岐点 B1 からの分岐ロールアウト:
#       (1) arms1   : --front-from-disk --levels <9 設定> --check-naive --shadow
#                     E44b5、ZEROSb5、E10b5・E20b5・E30b5（範囲 10・20・30）、E44b1（β=1）、E10Lb10（LeRobot 既定）、
#                     H44b5・R44b5（次元ごとの範囲）と、ガイダンスなしのまま（naive_B1）
#       (2) arms2_Ze: --s6-src <同じフォルダ> --s6-a-dir E44b5_B1 --levels E44b5 --s6-arms Ze
#                     （E44b5 の分岐ロールアウトを、閉じ始めから 1.0 s 後の最初の推論で ZEROSb5 に切り替える）
#   <方策>:<シード>:T    フルロールアウト：2,000 試行すべてを最初から ZEROSb5・E10Lb10・E44b5 で実行する（失敗で選ばない）
#                       --front-from-disk --levels= --through-levels ZEROSb5,E10Lb10,E44b5        -> <out>\<設定>_T0
#   pi05:<シード>:L2      上限のステップ数を 2 倍にした分岐ロールアウト：B1 のある試行を --front-from-disk --limit-scale 2 で
#                       最初から実行し直し（分岐点の前はガイダンスなし）、B1 から E44b5・ZEROSb5・ガイダンスなし
#                       -> outputs\libero\s8_lim2_pi05_<シード>
# branch_libero.py は json が既にある条件を飛ばすので、pi05 のシード 3000・5000 は run_s4_arms.ps1 の条件をそのまま使い、新しい設定だけを実行する。
# 基準ロールアウトはこの計算機で実行したものに限る（run_header.json の tag が A）。計算機 B のシードは B で実行する。
# 記録: pi05 -> outputs\libero\s4_pi05_<シード>、sv -> outputs\libero\s8_sv_<シード>（2,000 試行の front が要る）。
# ログ: <dir>\s8_arms_job.log（始めと終わり）、<dir>\s8_arms1.log・s8_arms2_Ze.log・s8_through.log・s8_lim2.log。
#       全体のログ outputs\libero\s8_arms_queue_A.log、最後の行 "ALL DONE exit=<rc>"。
# 始める前に毎回、GPU が空くまで待つ（ほかの仕事と同時に動かすと、遅くなるか落ちる）。
# 済んだ試行は飛ばすので、もう一度起動すると続きから実行する。失敗した段は最大 6 回まで起動し直す。
# 止めるときは、実行中の仕事のフォルダに STOP を作る（その段と、後の仕事を止める）。もう一度始める前に消す。
# -DryRun: 確かめと、実行するコマンドだけを表示する（何も起動せず、ログも書かない）。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。
param([Parameter(Mandatory = $true)][string[]]$Jobs, [string]$WaitLog = '', [switch]$DryRun, [string]$EnvRoot = 'C:\PAI\libero_env')
$ErrorActionPreference = 'Continue'
$levels = 'E44b5,ZEROSb5,E10b5,E20b5,E30b5,E44b1,E10Lb10,H44b5,R44b5'
$through = 'ZEROSb5,E10Lb10,E44b5'
$lim2levels = 'E44b5,ZEROSb5'
$machine = 'A'
$root = Split-Path -Parent $PSScriptRoot
$code = $root
$py = Join-Path $EnvRoot 'venv\Scripts\python.exe'
$pol = Join-Path $EnvRoot 'hf_home\hub\models--lerobot--pi05_libero_finetuned_v044\snapshots\7152f13e34c6c115d808aea0e5d08aca74eac14b'
$lib = Join-Path $root 'outputs\libero'
$qlog = Join-Path $lib 's8_arms_queue_A.log'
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
$Jobs = @($Jobs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
foreach ($j in $Jobs) { if ($j -notmatch '^((pi05|sv):\d{4}(:T)?|pi05:\d{4}:L2)$') { throw "bad job '$j' (want <pi05|sv>:<seed>, <pi05|sv>:<seed>:T or pi05:<seed>:L2)" } }
Q "=== S8 arms queue start on $machine (pid $PID) jobs=$($Jobs -join ',') levels=$levels through=$through lim2=$lim2levels wait=$WaitLog"
foreach ($f in 'libero\branch_libero.py', 'libero\pi05_lowmem.py', 'libero\make_stems_b1.py', 'src\recovla\policy\rtc_guided.py') {
    Q "sha256 $f $((Get-FileHash -Algorithm SHA256 (Join-Path $code $f)).Hash.ToLower())"
}
if ($WaitLog -and -not $DryRun) {
    while ($true) {
        if ((Test-Path $WaitLog) -and ((Get-Content $WaitLog -Tail 3) -match 'ALL DONE')) { break }
        Start-Sleep 120
    }
    Q "wait log done: $WaitLog"
}
$worst = 0
foreach ($j in $Jobs) {
    $parts = $j -split ':'
    $model = $parts[0]
    $seed = $parts[1]
    $kind = 'B1'
    if ($parts.Count -gt 2) { $kind = $parts[2] }
    if ($model -eq 'pi05') {
        $out = Join-Path $lib "s4_pi05_$seed"
        $extra = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem')
    } else {
        $out = Join-Path $lib "s8_sv_$seed"
        $extra = @()
    }
    $hdr = Join-Path $out 'run_header.json'
    $nf = @(Get-ChildItem (Join-Path $out 'front') -Filter *.json -ErrorAction SilentlyContinue).Count
    if ($nf -ne 2000) { Q "job $j : front has $nf/2000 trials -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    if (-not (Test-Path $hdr)) { Q "job $j : no run_header.json -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    $bak = Join-Path $out 'run_header_before_s8.json'
    $hdrFirst = $hdr
    if (Test-Path $bak) { $hdrFirst = $bak }
    $tag = (Get-Content $hdrFirst -Raw | ConvertFrom-Json).tag
    if ($tag -ne $machine) { Q "job $j : first half was run with tag '$tag', not on this machine -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    $common = @('--init', '0-49', '--seed', $seed, '--d', '4', '--s', '6', '--tag', $machine) + $extra
    $work = $out
    $stems = ''
    if ($kind -eq 'B1') {
        $steps = @(
            @{ name = 's8_arms1'; args = @('--out', $out, '--front-from-disk', '--levels', $levels, '--check-naive', '--shadow') },
            @{ name = 's8_arms2_Ze'; args = @('--out', $out, '--s6-src', $out, '--s6-a-dir', 'E44b5_B1', '--levels', 'E44b5', '--s6-arms', 'Ze') }
        )
    } elseif ($kind -eq 'T') {
        $steps = @(
            @{ name = 's8_through'; args = @('--out', $out, '--front-from-disk', '--levels=', '--through-levels', $through) }
        )
    } else {
        $work = Join-Path $lib "s8_lim2_${model}_$seed"
        $stems = Join-Path $work 'stems_b1.txt'
        $steps = @(
            # --front-from-disk: 起動し直したとき、2 倍の上限で実行した基準ロールアウトを実行し直さずに記録から読む
            # （π0.5 は描画のまれな揺らぎで、実行し直すと記録と違うことがある）
            @{ name = 's8_lim2'; args = @('--out', $work, '--front-from-disk', '--limit-scale', '2', '--stems-file', $stems, '--levels', $lim2levels, '--check-naive') }
        )
    }
    $log = Join-Path $work 's8_arms_job.log'
    if ($DryRun) {
        Q "job $j : ok (kind $kind, front 2000, tag $tag, dir $work, STOP present: $(Test-Path (Join-Path $work 'STOP')))"
        if ($stems) { Q "  stems: $py -I $code\libero\make_stems_b1.py --front $out\front --out $stems" }
        foreach ($st in $steps) { Q "  $($st.name): $py -I -u $code\libero\branch_libero.py $(($st.args + $common) -join ' ')" }
        continue
    }
    if ($kind -ne 'L2' -and -not (Test-Path $bak)) { Copy-Item $hdr $bak }
    New-Item -ItemType Directory -Force $work | Out-Null
    $rc = 0
    if ($stems -and -not (Test-Path $stems)) {
        & $py -I (Join-Path $code 'libero\make_stems_b1.py') --front (Join-Path $out 'front') --out $stems *>> (Join-Path $work 's8_lim2.log')
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $stems)) { $rc = 5; "$(Get-Date -Format s) stems list failed" | Out-File -Append -Encoding utf8 $log }
    }
    foreach ($st in $steps) {
        if ($rc -ne 0) { break }
        "$(Get-Date -Format s) === $($st.name) start (pid $PID) job=$j" | Out-File -Append -Encoding utf8 $log
        $starts = 0
        while ($true) {
            if (Test-Path (Join-Path $work 'STOP')) { $rc = 3; break }
            Wait-Gpu "$j $($st.name)"
            $starts++
            & $py -I -u (Join-Path $code 'libero\branch_libero.py') @($st.args + $common) *>> (Join-Path $work "$($st.name).log")
            $rc = $LASTEXITCODE
            "$(Get-Date -Format s) $($st.name) exit=$rc (start $starts)" | Out-File -Append -Encoding utf8 $log
            if ($rc -eq 0 -or $rc -eq 3) { break }
            if ($starts -ge 6) { break }
            Start-Sleep 60
        }
    }
    Q "job $j exit=$rc"
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
