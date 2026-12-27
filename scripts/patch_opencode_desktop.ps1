<#
.SYNOPSIS
    Safely patches OpenCode CLI & OpenCode Desktop settings to add the local NemoChonk-Nano-95B provider.
.DESCRIPTION
    1. Adds/updates the "nemochonk" provider in %USERPROFILE%\.config\opencode\opencode.jsonc (or opencode.json).
    2. Marks "nemochonk/nemochonk-nano-95b" as visible in %APPDATA%\ai.opencode.desktop\opencode.global.dat
       so it appears immediately in OpenCode Desktop's model selector.
    Creates timestamped .bak backups before modifying any file.
#>
param(
    [int]$Port = 8000,
    [int]$MaxSeqLen = 1048576,
    [int]$MaxOutput = 8192,
    [string]$ProviderId = "nemochonk",
    [string]$ModelId = "nemochonk-nano-95b",
    [string]$CompactionBuffer = "50%"
)

$ErrorActionPreference = "Stop"

# 1. Locate OpenCode config file (prefer existing opencode.jsonc, else opencode.json)
$configDir = Join-Path $env:USERPROFILE ".config\opencode"
if (-not (Test-Path $configDir)) {
    New-Item -ItemType Directory -Path $configDir -Force | Out-Null
}
$jsoncPath = Join-Path $configDir "opencode.jsonc"
$jsonPath  = Join-Path $configDir "opencode.json"
$configPath = if (Test-Path $jsoncPath) { $jsoncPath } elseif (Test-Path $jsonPath) { $jsonPath } else { $jsoncPath }

# Use Python (from repo .venv or system python) for clean UTF-8 JSON/JSONC parsing without PS5.1 UTF-8 BOM bugs!
$repoRoot = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

$desktopDir = Join-Path $env:APPDATA "ai.opencode.desktop"
$globalDat  = Join-Path $desktopDir "opencode.global.dat"

$running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'opencode' }
if ($running) {
    Write-Warning "OpenCode Desktop appears to be running (PID: $(($running | ForEach-Object Id) -join ', '))."
    Write-Warning "opencode.jsonc will be patched now, but restart OpenCode Desktop afterwards to reload the provider."
    Write-Warning "To persist visibility in opencode.global.dat cleanly, close OpenCode Desktop before re-running this script."
}

$pyCode = @'
import json
import os
import re
import shutil
import sys
from datetime import datetime

config_path, global_dat, port, max_seq, max_out, prov_id, model_id, desktop_running, compaction_buf = sys.argv[1:10]
port = int(port)
max_seq = int(max_seq)
max_out = int(max_out)
desktop_running = desktop_running == "1"

def strip_jsonc_comments(text: str) -> str:
    # Strip // and /* */ comments outside strings + trailing commas
    out = []
    i, n = 0, len(text)
    in_str = False
    esc = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == '/' and i + 1 < n and text[i + 1] == '/':
                i += 2
                while i < n and text[i] not in ('\r', '\n'):
                    i += 1
            elif ch == '/' and i + 1 < n and text[i + 1] == '*':
                i += 2
                while i + 1 < n and not (text[i] == '*' and text[i + 1] == '/'):
                    i += 1
                i += 2
            else:
                out.append(ch)
                i += 1
    cleaned = "".join(out)
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
    return cleaned

ts = datetime.now().strftime("%Y%m%d_%H%M%S")

# --- 1. Patch opencode.jsonc / opencode.json ---
if os.path.exists(config_path):
    raw = open(config_path, "r", encoding="utf-8-sig").read()
    cfg = json.loads(strip_jsonc_comments(raw)) if raw.strip() else {}
    bak = f"{config_path}.bak_{ts}"
    shutil.copy2(config_path, bak)
    print(f"[Backup]  {bak}")
else:
    cfg = {"$schema": "https://opencode.ai/config.json"}

providers = cfg.setdefault("provider", {})
providers[prov_id] = {
    "name": "NemoChonk-Nano-95B (Local SM120)",
    "npm": "@ai-sdk/openai-compatible",
    "options": {
        "baseURL": f"http://127.0.0.1:{port}/v1",
        "apiKey": "local",
    },
    "models": {
        model_id: {
            "name": "NemoChonk-Nano-95B (Q3+4b, 1M DSA, Vision)",
            "tool_call": True,
            "reasoning": True,
            "attachment": True,
            "modalities": {
                "input": ["text", "image"],
                "output": ["text"],
            },
            "limit": {
                "context": max_seq,
                "output": max_out,
            },
        }
    },
}

if compaction_buf:
    compaction = cfg.setdefault("compaction", {})
    compaction.setdefault("buffer", compaction_buf)

with open(config_path, "w", encoding="utf-8", newline="\n") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
print(f"[Patched] {config_path}")
print(f"          provider={prov_id} | model={model_id} | baseURL=http://127.0.0.1:{port}/v1 | context={max_seq} | compaction.buffer={cfg.get('compaction', {}).get('buffer')}")

# --- 2. Patch OpenCode Desktop visibility in opencode.global.dat ---
if os.path.exists(global_dat):
    if desktop_running:
        print(f"[Skipped] {global_dat} (OpenCode Desktop is currently running; close it and re-run if the model is hidden in the picker)")
    else:
        raw_dat = open(global_dat, "r", encoding="utf-8-sig").read()
        dat = json.loads(raw_dat)
        model_state = json.loads(dat.get("model", "{}"))
        user_list = model_state.setdefault("user", [])
        found = False
        for entry in user_list:
            if entry.get("providerID") == prov_id and entry.get("modelID") == model_id:
                entry["visibility"] = "show"
                found = True
                break
        if not found:
            user_list.append({
                "modelID": model_id,
                "providerID": prov_id,
                "visibility": "show",
            })
        dat["model"] = json.dumps(model_state, ensure_ascii=False, separators=(",", ":"))
        bak_dat = f"{global_dat}.bak_{ts}"
        shutil.copy2(global_dat, bak_dat)
        print(f"[Backup]  {bak_dat}")
        with open(global_dat, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dat, f, indent="\t", ensure_ascii=False)
        print(f"[Patched] {global_dat} (added {prov_id}/{model_id} visibility=show)")
else:
    print(f"[Info]    OpenCode Desktop store not found at {global_dat} (skipped)")
'@

$tmpPy = Join-Path $env:TEMP "patch_opencode_nemochonk.py"
[System.IO.File]::WriteAllText($tmpPy, $pyCode, (New-Object System.Text.UTF8Encoding($false)))
try {
    $isRun = if ($running) { "1" } else { "0" }
    & $py $tmpPy $configPath $globalDat $Port $MaxSeqLen $MaxOutput $ProviderId $ModelId $isRun $CompactionBuffer
    if ($LASTEXITCODE -ne 0) {
        throw "Patch script failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpPy
}
