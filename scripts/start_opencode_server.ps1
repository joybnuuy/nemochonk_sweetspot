<#
.SYNOPSIS
    Patches OpenCode Desktop settings and starts the local NemoChonk-Nano-95B OpenAI-compatible server.
.EXAMPLE
    .\scripts\start_opencode_server.ps1
    .\scripts\start_opencode_server.ps1 -Port 8000 -MaxSeqLen 32768
    .\scripts\start_opencode_server.ps1 -NoThinking -SkipPatch
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [int]$MaxSeqLen = 1048576,
    [int]$MaxOutput = 8192,
    [int]$DsaThresh = 16384,
    [int]$KvRamMb = 1800,
    [double]$EvictQ3Ratio = 0.45,
    [double]$PsrScale = 0.85,
    [string]$ControlVector = "",
    [double]$ControlVectorScale = 1.0,
    [string]$ControlVectorLayers = "",
    [switch]$NoThinking,
    [switch]$Profile,
    [switch]$SkipPatch
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repoRoot "nemochonk-rs\target\release\nemochonk.exe"

if (-not (Test-Path $exe)) {
    throw "nemochonk.exe not found at $exe. Build first with cargo build --release inside nemochonk-rs."
}

if (-not $SkipPatch) {
    Write-Host "=== Patching OpenCode Desktop settings ===" -ForegroundColor Cyan
    & (Join-Path $PSScriptRoot "patch_opencode_desktop.ps1") -Port $Port -MaxSeqLen $MaxSeqLen -MaxOutput $MaxOutput
}

$argsList = @(
    "serve",
    "--host", $BindHost,
    "--port", "$Port",
    "--max-seq-len", "$MaxSeqLen",
    "--dsa-thresh", "$DsaThresh",
    "--kv-ram-mb", "$KvRamMb",
    "--evict-q3-ratio", "$EvictQ3Ratio",
    "--e8p-psr-scale", "$PsrScale",
    "--model-name", "nemochonk-nano-95b"
)
if ($NoThinking) { $argsList += "--no-thinking" }
if ($Profile)    { $argsList += "--profile" }
if ($ControlVector -ne "") {
    $argsList += @("--control-vector", $ControlVector, "--control-vector-scale", "$ControlVectorScale")
    if ($ControlVectorLayers -ne "") {
        $argsList += @("--control-vector-layers", $ControlVectorLayers)
    }
}

Write-Host ""
Write-Host "=== Starting NemoChonk-Nano-95B Server for OpenCode ===" -ForegroundColor Green
Write-Host "Endpoint : http://${BindHost}:${Port}/v1"
Write-Host "Model ID : nemochonk/nemochonk-nano-95b"
Write-Host "Context  : $MaxSeqLen tokens (SplitZip-BF16 K + FP8 V + Native DSA top-2048 > $DsaThresh) | KV RAM=${KvRamMb}MB"
Write-Host "Experts  : Q3 ratio=$EvictQ3Ratio | PSR scale=$PsrScale"
Write-Host "Press Ctrl+C to stop."
Write-Host ""

Push-Location $repoRoot
try {
    & $exe @argsList
} finally {
    Pop-Location
}
