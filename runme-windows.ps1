<#
.SYNOPSIS  Run Gameplay Clipper on a video (Windows).
.EXAMPLE   .\runme-windows.ps1 "C:\Videos\my gameplay.mp4"
.EXAMPLE   .\runme-windows.ps1 "C:\Videos\my gameplay.mp4" -Clips 3 -AnalyzeOnly
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Video,
    [int]$Clips = 5,
    [switch]$AnalyzeOnly,
    [switch]$NoTranscribe
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path -LiteralPath $Video -PathType Leaf)) { throw "Video not found: $Video" }
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw "FFmpeg not found. Install it with: winget install --id Gyan.FFmpeg -e  (then open a new PowerShell window)"
}

$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host 'Creating virtual environment (first run only)...'
    py -3.11 -m venv .venv
    & $python -m pip install -r .\requirements-lock.txt
}

$stem = [IO.Path]::GetFileNameWithoutExtension($Video)
$out = Join-Path '.\runs' ("${stem}-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))

$argv = @('-u', '.\clipper_v02.py', $Video, '--out', $out, '--clips', $Clips)
if (-not $NoTranscribe) { $argv += '--transcribe' }
if ($AnalyzeOnly) { $argv += '--analyze-only' }

& $python @argv
if ($LASTEXITCODE -ne 0) { throw "Clipper failed (exit $LASTEXITCODE)" }
Write-Host "Done. Output: $out"
Invoke-Item -LiteralPath $out
