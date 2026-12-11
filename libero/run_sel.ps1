# 選定法が選んだ設定が範囲 10（E10b5）でなく、その設定のフルロールアウトがまだないとき、その設定のフルロールアウトを実行する。
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_sel.ps1 -Machine A|B -Jobs pi05:7000|sv:4000 -Level <設定> [-DryRun] [-EnvRoot <LIBERO の環境>] [-LibB <B の記録の置き場所>]
# 選定法の選択（m1_analysis.json の全候補からの選択）が E10b5 でない方策だけで、ほかのフルロールアウトと同じシード・同じ基準ロールアウトから実行する。
# -Level に指定できるのは、ガイダンスなしの記録の再生の候補のうちフルロールアウトのない設定（E06b5・E08b5・E12b5・E14b5・E10Lb5・E10b10・E30b5）。
# 入口は libero\through_extra.py（branch_libero.py に adherence_sample.py の EXTRA の設定を足して実行する）。
# 段は run_s12.ps1 と同じ: (1) 基準ロールアウト（2,000 試行）を <out>\front に写す（ファイルの数とバイト数を照らす）
#   (2) through_extra.py --front-from-disk --levels= --through-levels <Level> -> <out>\<Level>_T0
# 計算機 B では、先に libero\through_extra.py と libero\adherence_sample.py を <EnvRoot>\code_s8\libero の branch_libero.py の隣に写す。
# 出力: <lib>\sel_<方策>_<seed>。全体のログ <lib>\sel_queue_<machine>.log、最後の行 "ALL DONE exit=<rc>"。
# 済んだ試行は飛ばす（もう一度起動すると続きから実行する）。止めるときは <out>\STOP を作る。
# -EnvRoot: setup_libero_env.ps1 で作った LIBERO の環境の置き場所。-LibB: 計算機 B で記録を置くフォルダ。
param([Parameter(Mandatory = $true)][ValidateSet('A', 'B')][string]$Machine,
      [Parameter(Mandatory = $true)][string[]]$Jobs,
      [Parameter(Mandatory = $true)][ValidateSet('E06b5', 'E08b5', 'E12b5', 'E14b5', 'E10Lb5', 'E10b10', 'E30b5')][string]$Level,
      [switch]$DryRun,
      [string]$EnvRoot = 'C:\PAI\libero_env', [string]$LibB = 'C:\PAI\s4_out')
$ErrorActionPreference = 'Continue'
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
$qlog = Join-Path $lib "sel_queue_$Machine.log"
function Q($m) { if ($DryRun) { "DRYRUN $m" } else { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $qlog } }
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
foreach ($f in 'libero\branch_libero.py', 'libero\through_extra.py', 'libero\adherence_sample.py') {
    if (-not (Test-Path (Join-Path $code $f))) { throw "missing $code\$f" }
}
Q "=== SEL queue start on $Machine (pid $PID) jobs=$($Jobs -join ',') level=$Level scope=$($scope -join ' ')"
foreach ($f in 'libero\branch_libero.py', 'libero\through_extra.py', 'libero\adherence_sample.py', 'libero\pi05_lowmem.py', 'src\recovla\policy\rtc_guided.py') {
    $p = Join-Path $code $f
    if (Test-Path $p) { Q "sha256 $f $((Get-FileHash -Algorithm SHA256 $p).Hash.ToLower())" } else { Q "sha256 $f (missing)" }
}
$worst = 0
foreach ($j in $Jobs) {
    $model, $seed = $j -split ':'
    $src = Join-Path $lib $(if ($model -eq 'pi05') { "s4_pi05_$seed" } else { "s8_sv_$seed" })
    $out = Join-Path $lib "sel_${model}_$seed"
    $extra = @()
    if ($model -eq 'pi05') { $extra = @('--policy', $pol, '--rename-map', 'none', '--no-compile', '--pi05-lowmem') }
    $argv = @('--out', $out, '--front-from-disk', '--levels=', '--through-levels', $Level) + $scope + @('--seed', $seed, '--d', '4', '--s', '6', '--tag', $Machine) + $extra
    $ss = Dir-Stat (Join-Path $src 'front')
    $hdr = Join-Path $src 'run_header_before_s8.json'
    if (-not (Test-Path $hdr)) { $hdr = Join-Path $src 'run_header.json' }
    if ($ss.json -ne $nFront) { Q "job $j : source front has $($ss.json)/$nFront trials ($src) -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    if (-not (Test-Path $hdr)) { Q "job $j : no run_header in $src -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    $tag = (Get-Content $hdr -Raw | ConvertFrom-Json).tag
    if ($tag -ne $Machine) { Q "job $j : first half was run with tag '$tag', not on this machine -> skipped"; $worst = [Math]::Max($worst, 2); continue }
    if ($DryRun) {
        Q "job $j : ok (source $src, front $($ss.json) trials / $($ss.n) files / $($ss.bytes) B, tag $tag) -> $out (STOP present: $(Test-Path (Join-Path $out 'STOP')))"
        Q "  sel_through: $py -I -u $code\libero\through_extra.py $($argv -join ' ')"
        continue
    }
    New-Item -ItemType Directory -Force $out | Out-Null
    $log = Join-Path $out 'sel_job.log'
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
        "$(Get-Date -Format s) === sel_through start (pid $PID) job=$j level=$Level" | Out-File -Append -Encoding utf8 $log
        $starts = 0
        while ($true) {
            if (Test-Path (Join-Path $out 'STOP')) { $rc = 3; break }
            Wait-Gpu "$j sel_through"
            $starts++
            & $py -I -u (Join-Path $code 'libero\through_extra.py') @argv *>> (Join-Path $out 'sel_through.log')
            $rc = $LASTEXITCODE
            "$(Get-Date -Format s) sel_through exit=$rc (start $starts)" | Out-File -Append -Encoding utf8 $log
            if ($rc -eq 0 -or $rc -eq 3) { break }
            if ($starts -ge 6) { break }
            Start-Sleep 60
        }
    }
    if ($rc -eq 0) {
        $nt = @(Get-ChildItem (Join-Path $out "${Level}_T0") -Filter *.json -ErrorAction SilentlyContinue).Count
        if ($nt -ne $nFront) { "$(Get-Date -Format s) ${Level}_T0 has $nt/$nFront trials" | Out-File -Append -Encoding utf8 $log; $rc = 5 }
    }
    Q "job $j exit=$rc"
    $worst = [Math]::Max($worst, $rc)
    if ($rc -eq 3) { break }
}
Q "ALL DONE exit=$worst"
exit $worst
