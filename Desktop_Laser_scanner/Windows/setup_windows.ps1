$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppDir = Split-Path -Parent $ScriptDir

Set-Location $AppDir

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host ""
Write-Host "Windows setup complete."
Write-Host "Activate with: $AppDir\.venv\Scripts\Activate.ps1"
Write-Host "Run with: $AppDir\.venv\Scripts\python.exe -m app.main"
