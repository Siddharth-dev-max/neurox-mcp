<#
.SYNOPSIS
    One-command installer for Neurox MCP (v1.0.0) on Windows.
.DESCRIPTION
    Installs uv if missing, builds a clean machine-native .venv from uv.lock,
    verifies neurox-mcp, and prints a ready-to-paste MCP client JSON config
    with your exact local executable path.
.PARAMETER CoreOnly
    Install only the lightweight core stack (skip optional [science] solvers).
.PARAMETER WithDev
    Also install pytest / pytest-asyncio dev dependencies.
.PARAMETER SkipVerify
    Skip the post-install Python import check.
#>
[CmdletBinding()]
param(
    [switch]$CoreOnly,
    [switch]$WithDev,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
Set-Location $RepoRoot

Write-Host ""
Write-Host "=== Neurox MCP v1.0.0 Installer (Windows) ===" -ForegroundColor Cyan

# 1. Ensure uv is installed
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "[1/3] 'uv' not found. Installing Astral uv..." -ForegroundColor Yellow
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCmd) {
        throw "uv was installed but is not on PATH yet. Please restart PowerShell and re-run .\install.ps1."
    }
} else {
    Write-Host "[1/3] Found uv: $($uvCmd.Source)" -ForegroundColor Green
}

# 2. Build local .venv from uv.lock
$syncArgs = @("sync")
if (-not $CoreOnly) {
    $syncArgs += @("--extra", "science")
}
if ($WithDev) {
    $syncArgs += @("--extra", "dev")
}

Write-Host "[2/3] Creating local .venv via: uv $($syncArgs -join ' ')" -ForegroundColor Cyan
& uv @syncArgs
if ($LASTEXITCODE -ne 0) {
    throw "uv sync failed with exit code $LASTEXITCODE."
}

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvExe = Join-Path $RepoRoot ".venv\Scripts\neurox-mcp.exe"
if (-not (Test-Path $VenvExe)) {
    throw "Expected executable not found at $VenvExe"
}

# 3. Quick verification & Lean 4 check
if (-not $SkipVerify) {
    Write-Host "[3/3] Verifying neurox-mcp installation..." -ForegroundColor Cyan
    $ver = & $VenvPython -c "import neurox_mcp; print(neurox_mcp.__version__)"
    if ($LASTEXITCODE -ne 0) {
        throw "Import verification failed."
    }
    Write-Host "      neurox-mcp v$ver installed cleanly." -ForegroundColor Green
}

$leanCmd = Get-Command lean -ErrorAction SilentlyContinue
if (-not $leanCmd) {
    Write-Host ""
    Write-Host "Optional: Lean 4 (elan) was not detected on PATH." -ForegroundColor Yellow
    Write-Host "  Low and Medium presets work immediately. For High / Extra High / Max / Ultra formal proofs, install elan:"
    Write-Host "  Invoke-WebRequest -Uri https://raw.githubusercontent.com/leanprover/elan/master/elan-init.ps1 -OutFile elan-init.ps1; .\elan-init.ps1"
} else {
    Write-Host "      Lean 4 detected: $($leanCmd.Source)" -ForegroundColor Green
}

# 4. Print ready-to-paste MCP client JSON
$JsonExePath = ($VenvExe -replace '\\', '/')
Write-Host ""
Write-Host "=== Ready-to-Paste MCP Client Config ===" -ForegroundColor Green
Write-Host "Paste into Antigravity (mcp_config.json), Claude Desktop (claude_desktop_config.json), Cursor (~/.cursor/mcp.json), or Gemini CLI (~/.gemini/settings.json):"
Write-Host ""
@"
{
  "mcpServers": {
    "neurox-mcp": {
      "command": "$JsonExePath",
      "args": [],
      "env": {
        "NEUROX_OPENALEX_EMAIL": "your-email@example.com"
      }
    }
  }
}
"@ | Write-Host
Write-Host ""
Write-Host "Done! Restart/reload your MCP client to activate neurox-mcp." -ForegroundColor Cyan
