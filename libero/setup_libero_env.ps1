# LIBERO の環境を、短いパス（既定 C:\PAI\libero_env）に、ネットワークを使わずに作る。計算機 A・B で同じスクリプトを使い、同じファイルにそろえる。
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup_libero_env.ps1 -Src <folder> [-EnvRoot C:\PAI\libero_env] [-Force]
#
# <folder> に要るもの: manifest.json、wheelhouse\*.whl、assets\、hf_home\hub\...、python\（CPython 3.12.14 の本体）。
# 段: 入力を確かめる（manifest.json の SHA256 と照らす）-> Python の本体を写す -> venv -> wheelhouse から pip install --no-index --no-deps
# （requirements_lock.txt の版のとおり）-> assets と重みを写す -> もう一度 SHA256 を照らす
# -> apply_patches.py（Windows の回避策）-> check_env.py（import と静的な確かめ。シミュレーションは回さない）。
# ログ: <EnvRoot>\setup.log、各段の出力は <EnvRoot>\setup_logs\。成功すると最後の行が "SETUP DONE ok"。
# -Force: venv があれば作り直す（消すのは venv だけ。assets と重みはもう一度写して合わせる）。
param(
    [Parameter(Mandatory = $true)][string]$Src,
    [string]$EnvRoot = 'C:\PAI\libero_env',
    [switch]$Force
)
$ErrorActionPreference = 'Continue'
$code = $PSScriptRoot
$lock = Join-Path $code 'requirements_lock.txt'
New-Item -ItemType Directory -Force $EnvRoot | Out-Null
$logDir = Join-Path $EnvRoot 'setup_logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $EnvRoot 'setup.log'
# L は画面に書く（パイプラインには流さない）ので、下の関数は値だけを返せる
function L($m) { $s = "$(Get-Date -Format s) $m"; $s | Out-File -Append -Encoding utf8 $log; Write-Host $s }
function Quote([string]$a) { if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a } }
function RunStep([string]$name, [string]$exe, [string[]]$argv) {
    $o = Join-Path $logDir "$name.out"
    $p = Start-Process -FilePath $exe -ArgumentList (($argv | ForEach-Object { Quote $_ }) -join ' ') -NoNewWindow -Wait -PassThru -RedirectStandardOutput $o -RedirectStandardError "$o.err"
    $tail = (Get-Content $o -Tail 3 -ErrorAction SilentlyContinue) -join ' | '
    L "$name exit=$($p.ExitCode) $tail"
    return $p.ExitCode
}
function Mirror([string]$from, [string]$to, [string]$name) {
    robocopy $from $to /MIR /XD __pycache__ /NP /NFL /NDL /R:2 /W:5 /LOG:"$logDir\robocopy_$name.txt" | Out-Null
    $e = $LASTEXITCODE
    L "robocopy $name exit=$e"
    return ($e -lt 8)
}

L "=== setup start EnvRoot=$EnvRoot Force=$Force code=$code"
if ($EnvRoot.Length -gt 24) { L "STOP: EnvRoot is longer than 24 chars (path-length workaround)"; exit 2 }
foreach ($p in 'manifest.json', 'wheelhouse', 'assets', 'hf_home', 'python') {
    if (-not (Test-Path (Join-Path $Src $p))) { L "STOP: missing $p in the source folder"; exit 2 }
}
$man = Join-Path $Src 'manifest.json'
$lockSha = (Get-FileHash $lock -Algorithm SHA256).Hash.ToLower()
if (-not (Select-String -Path $man -SimpleMatch "`"lock_sha256`": `"$lockSha`"" -Quiet)) { L "STOP: requirements_lock.txt does not match manifest.json"; exit 2 }
L "lock sha256 $lockSha matches the manifest"

$venv = Join-Path $EnvRoot 'venv'
if (Test-Path $venv) {
    if (-not $Force) { L "STOP: $venv exists; run again with -Force to rebuild it"; exit 2 }
    $junction = Join-Path $venv 'Lib\site-packages\libero\libero\assets'
    if (Test-Path $junction) { [System.IO.Directory]::Delete($junction, $false) }
    Remove-Item -Recurse -Force $venv
    L "removed old venv"
}

# 1 Python の本体
if (-not (Mirror (Join-Path $Src 'python') (Join-Path $EnvRoot 'python') 'python')) { L "STOP: copy of python failed"; exit 3 }
$bpy = Join-Path $EnvRoot 'python\python.exe'
$mf = Join-Path $code 'libero_manifest.py'
if ((RunStep 'check_python' $bpy @('-I', $mf, 'check', '--manifest', $man, '--section', 'python', '--root', (Join-Path $EnvRoot 'python'))) -ne 0) { L "STOP: base python differs from the manifest"; exit 3 }
if ((RunStep 'check_wheelhouse' $bpy @('-I', $mf, 'check', '--manifest', $man, '--section', 'wheelhouse', '--root', (Join-Path $Src 'wheelhouse'))) -ne 0) { L "STOP: wheelhouse differs from the manifest"; exit 3 }

# 2 venv とパッケージ（版は requirements_lock.txt の指定のとおり、依存の解決なし、ネットワークなし）
if ((RunStep 'venv' $bpy @('-I', '-m', 'venv', $venv)) -ne 0) { L "STOP: venv failed"; exit 4 }
$vpy = Join-Path $venv 'Scripts\python.exe'
if ((RunStep 'pip_install' $vpy @('-I', '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check', '--no-cache-dir', '--find-links', (Join-Path $Src 'wheelhouse'), '-r', $lock)) -ne 0) { L "STOP: pip install failed (see setup_logs\pip_install.out.err)"; exit 4 }

# 3 assets と重み
if (-not (Mirror (Join-Path $Src 'assets') (Join-Path $EnvRoot 'assets') 'assets')) { L "STOP: copy of assets failed"; exit 5 }
if (-not (Mirror (Join-Path $Src 'hf_home') (Join-Path $EnvRoot 'hf_home') 'hf_home')) { L "STOP: copy of hf_home failed"; exit 5 }
foreach ($sec in 'assets', 'hf_home') {
    if ((RunStep "check_$sec" $bpy @('-I', $mf, 'check', '--manifest', $man, '--section', $sec, '--root', (Join-Path $EnvRoot $sec))) -ne 0) { L "STOP: $sec differs from the manifest"; exit 5 }
}

# 4 回避策と静的な確かめ
if ((RunStep 'apply_patches' $vpy @('-I', (Join-Path $code 'apply_patches.py'), '--env-root', $EnvRoot)) -ne 0) { L "STOP: apply_patches failed"; exit 6 }
if ((RunStep 'check_env' $vpy @('-I', (Join-Path $code 'check_env.py'), '--env-root', $EnvRoot, '--lock', $lock)) -ne 0) { L "STOP: check_env failed (see setup_logs\check_env.out)"; exit 7 }

$manSha = (Get-FileHash $man -Algorithm SHA256).Hash.ToLower()
$ok = "setup ok $(Get-Date -Format s)`nlock_sha256 $lockSha`nmanifest_sha256 $manSha`ncode $code`n"
[System.IO.File]::WriteAllText((Join-Path $EnvRoot 'SETUP_OK.txt'), $ok)
L "SETUP DONE ok (manifest $manSha)"
exit 0
