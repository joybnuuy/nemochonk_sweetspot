param(
    [switch]$PatchOpenCode,
    [switch]$InstallStartup,
    [switch]$UninstallStartup
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$TrayExe = Join-Path $RepoRoot "nemochonk-rs\target\release\nemochonk-tray.exe"
$CfgPath = Join-Path $RepoRoot "tray_config.json"
$ExampleCfg = Join-Path $RepoRoot "tray_config.example.json"
$StartupLnk = Join-Path ([Environment]::GetFolderPath("Startup")) "NemoChonk Tray.lnk"

if ($UninstallStartup) {
    if (Test-Path $StartupLnk) {
        Remove-Item -Force $StartupLnk
        Write-Host "[nemochonk-tray] Removed Startup shortcut: $StartupLnk"
    } else {
        Write-Host "[nemochonk-tray] No Startup shortcut found."
    }
    exit 0
}

if (-not (Test-Path $TrayExe)) {
    Write-Error "Missing $TrayExe. Build both binaries first: cd nemochonk-rs; cargo build --release --bins"
}

if (-not (Test-Path $CfgPath) -and (Test-Path $ExampleCfg)) {
    Copy-Item $ExampleCfg $CfgPath
    Write-Host "[nemochonk-tray] Created $CfgPath from tray_config.example.json"
}

if ($PatchOpenCode) {
    $PatchScript = Join-Path $PSScriptRoot "patch_opencode_desktop.ps1"
    if (Test-Path $PatchScript) {
        & $PatchScript
    }
}

if ($InstallStartup) {
    $Wsh = New-Object -ComObject WScript.Shell
    $Sc = $Wsh.CreateShortcut($StartupLnk)
    $Sc.TargetPath = $TrayExe
    $Sc.WorkingDirectory = $RepoRoot
    $Sc.Description = "NemoChonk-Nano-95B Auto-Load Tray Watchdog"
    $Sc.Save()
    Write-Host "[nemochonk-tray] Installed Windows Startup shortcut: $StartupLnk"
}

# Avoid launching duplicate tray instances
$existing = Get-Process -Name "nemochonk-tray" -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[nemochonk-tray] Already running (PID $($existing.Id -join ', ')). Check the Windows system tray."
    exit 0
}

Start-Process -FilePath $TrayExe -WorkingDirectory $RepoRoot
Write-Host "[nemochonk-tray] Started in Windows system tray."
Write-Host "  - Config: $CfgPath (right-click tray -> Edit Watchlist / Config)"
Write-Host "  - Web Control Panel (when loaded): left-click tray icon or open http://127.0.0.1:8000/ui"
