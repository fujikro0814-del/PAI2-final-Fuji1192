# requirements_lock.txt のすべてのパッケージの wheel を 1 つのフォルダ（wheelhouse）に集める（ネットワークが要る。計算機 A だけで実行する）。
# torch・torchvision は PyTorch の cu126 の配布元から、ほかは PyPI から取る。sdist しかないもの（bddl・docopt）はここで 1 回だけ
# wheel にするので、計算機 B では何も組み立てない。
# 使い方:
#   powershell -NoProfile -ExecutionPolicy Bypass -File download_wheelhouse.ps1 -Python <python.exe 3.12> -Out <dir>
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Lock = ''
)
if (-not $Lock) { $Lock = Join-Path $PSScriptRoot 'requirements_lock.txt' }
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out '_download.log'
function L($m) { $s = "$(Get-Date -Format s) $m"; $s | Out-File -Append -Encoding utf8 $log; $s }

$pins = @(Get-Content $Lock | Where-Object { $_ -match '^[A-Za-z0-9]' } | ForEach-Object { $_.Trim() })
$cu = @($pins | Where-Object { $_ -match '\+cu\d+$' })
$rest = @($pins | Where-Object { $_ -notmatch '\+cu\d+$' })
L "pins $($pins.Count) (cuda index $($cu.Count), pypi $($rest.Count))"

$tmpReq = Join-Path $Out '_pypi_req.txt'
[System.IO.File]::WriteAllText($tmpReq, (($rest -join "`n") + "`n"))

& $Python -I -m pip download --no-deps --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu126 -d $Out @cu
if ($LASTEXITCODE -ne 0) { L "STOP: torch download failed (exit $LASTEXITCODE)"; exit 2 }
L "torch wheels done"

& $Python -I -m pip wheel --no-deps --disable-pip-version-check --wheel-dir $Out -r $tmpReq
if ($LASTEXITCODE -ne 0) { L "STOP: pypi wheel step failed (exit $LASTEXITCODE)"; exit 3 }
Remove-Item $tmpReq
$n = @(Get-ChildItem $Out -Filter *.whl).Count
L "done: $n wheels in $Out"
