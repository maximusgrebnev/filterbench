<#
.SYNOPSIS
    Build portable Windows x64 FilterBench executables (.exe single-file and .zip portable folder).
.DESCRIPTION
    Creates zero-install portable Windows binaries with PyInstaller. User settings,
    custom presets, and Matplotlib font cache are stored next to FilterBench.exe
    inside FilterBench_Data\ (no installer, no registry writes).
.PARAMETER Mode
    "both" (default), "onefile" (single .exe), or "onedir" (fast-launch portable .zip).
.PARAMETER SkipTests
    Skip running pytest before packaging.
#>
[CmdletBinding()]
param(
    [ValidateSet("both", "onefile", "onedir")]
    [string]$Mode = "both",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== FilterBench Portable Windows Build ===" -ForegroundColor Cyan
Write-Host "Repo root : $RepoRoot"
Write-Host "Mode      : $Mode"

# 1. Pick Python environment (prefer uv, else local .venv, else system python)
$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if ($UseUv) {
    Write-Host "[1/4] Syncing dependencies with uv..." -ForegroundColor Yellow
    uv sync --group gui --group dev --extra ai
    $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
} else {
    $VenvDir = Join-Path $RepoRoot ".venv-win"
    $PyExe = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $PyExe)) {
        Write-Host "[1/4] Creating virtual environment in $VenvDir..." -ForegroundColor Yellow
        python -m venv $VenvDir
    }
    Write-Host "[1/4] Installing FilterBench + GUI + PyInstaller..." -ForegroundColor Yellow
    & $PyExe -m pip install --upgrade pip
    & $PyExe -m pip install -e ".[gui,ai]" pyinstaller pytest
}

# Read version dynamically from package
$Version = (& $PyExe -c "import filterbench; print(filterbench.__version__)").Trim()
Write-Host "Package version: v$Version" -ForegroundColor Green

$IconPath = Join-Path $RepoRoot "src\filterbench\ui\assets\filterbench_icon.ico"
if (-not (Test-Path $IconPath)) { throw "Monochrome Windows icon not found: $IconPath" }
Write-Host "App icon       : $IconPath" -ForegroundColor Green

# 2. Optional test gate
if (-not $SkipTests) {
    Write-Host "[2/4] Running portable runtime & core smoke tests..." -ForegroundColor Yellow
    $env:QT_QPA_PLATFORM = "offscreen"
    & $PyExe -m pytest tests/test_runtime_portable.py tests/test_track1_quickwins.py -q
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
}

$DistDir = Join-Path $RepoRoot "dist"
$ReleaseDir = Join-Path $DistDir "release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

# 3. Build single-file portable .exe
if ($Mode -eq "both" -or $Mode -eq "onefile") {
    Write-Host "[3/4] Building single-file portable EXE..." -ForegroundColor Yellow
    $env:FILTERBENCH_BUNDLE_MODE = "onefile"
    $env:FILTERBENCH_EXE_NAME = "FilterBench-Portable-v$Version-win64"
    & $PyExe -m PyInstaller --clean --noconfirm (Join-Path $RepoRoot "packaging\filterbench_win_portable.spec")

    $BuiltExe = Join-Path $DistDir "$($env:FILTERBENCH_EXE_NAME).exe"
    if (-not (Test-Path $BuiltExe)) { throw "Expected EXE not found: $BuiltExe" }
    Copy-Item $BuiltExe $ReleaseDir -Force
    Write-Host "Built single-file EXE: $BuiltExe" -ForegroundColor Green
}

# 4. Build fast-launch portable folder + .zip (zero extraction delay)
if ($Mode -eq "both" -or $Mode -eq "onedir") {
    Write-Host "[4/4] Building fast-launch portable folder (.zip)..." -ForegroundColor Yellow
    $env:FILTERBENCH_BUNDLE_MODE = "onedir"
    $env:FILTERBENCH_EXE_NAME = "FilterBench"
    & $PyExe -m PyInstaller --clean --noconfirm (Join-Path $RepoRoot "packaging\filterbench_win_portable.spec")

    $BundleDir = Join-Path $DistDir "FilterBench"
    if (-not (Test-Path (Join-Path $BundleDir "FilterBench.exe"))) {
        throw "Expected onedir FilterBench.exe not found in $BundleDir"
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $BundleDir "FilterBench_Data") | Out-Null

    $ZipPath = Join-Path $ReleaseDir "FilterBench-Portable-v$Version-win64.zip"
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    Compress-Archive -Path $BundleDir -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "Built portable ZIP: $ZipPath" -ForegroundColor Green
}

# Generate SHA-256 checksums for all release artifacts
$SumFile = Join-Path $ReleaseDir "SHA256SUMS.txt"
Get-ChildItem $ReleaseDir -File | Where-Object { $_.Name -ne "SHA256SUMS.txt" } | ForEach-Object {
    $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $($_.Name)"
} | Set-Content -Encoding UTF8 $SumFile

Write-Host "`n=== Build Complete ===" -ForegroundColor Cyan
Get-ChildItem $ReleaseDir | Format-Table Name, @{Label="Size (MB)"; Expression={[math]::Round($_.Length / 1MB, 2)}}
Write-Host "Checksums saved to: $SumFile"
