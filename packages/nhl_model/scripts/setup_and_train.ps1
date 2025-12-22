[CmdletBinding()]
param(
    [int]$StartSeason = 2022,
    [int]$EndSeason = 2022,
    [string]$Out = "models",
    [switch]$WithGoalie,
    [int]$GoalieWindow = 5,
    [string]$SavePredictions = "outputs/predictions.csv",
    [switch]$InstallEditable,
    [switch]$InstallRequirements
)

Write-Host "Setting up project and running training..."

# Move to project root (parent of script directory)
Set-Location -Path (Join-Path $PSScriptRoot "..")

# Ensure Python is available
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python not found on PATH. Install Python and try again."
    exit 1
}

# Create venv if it doesn't exist
if (-not (Test-Path ".\.venv\Scripts\Activate.ps1")) {
    Write-Host "Creating virtual environment .venv..."
    python -m venv .venv
}

Write-Host "Activating virtual environment..."
. .\.venv\Scripts\Activate.ps1

if ($InstallRequirements) {
    Write-Host "Installing requirements from requirements.txt..."
    pip install -r requirements.txt
}

if ($InstallEditable) {
    Write-Host "Installing package in editable mode (pip install -e .)..."
    pip install -e .
}

# Build training command
$cmd = "python -m src.train --start-season $StartSeason --end-season $EndSeason --out $Out --save-predictions `"$SavePredictions`""
if ($WithGoalie) { $cmd += " --with-goalie --goalie-window $GoalieWindow" }

Write-Host "Running training: $cmd"
Invoke-Expression $cmd

Write-Host "Training finished. If successful, predictions were saved to: $SavePredictions"
