<#
Run the whole project locally: refresh data, rebuild the dashboard tables, predict today's slate,
and serve the Rinklytics dashboard at http://localhost:8501 (Model Predictions page included).

  .\run_local.ps1                 # git pull data from your fork, rebuild, predict, serve
  .\run_local.ps1 -FetchApi       # pull box scores / odds from the NHL API on this machine instead
  .\run_local.ps1 -NoRefresh      # just serve what is already built
  .\run_local.ps1 -Lan            # also reachable from other devices on your network
  .\run_local.ps1 -Port 8600

The fork's GitHub Actions already commit fresh data daily, so the default refresh is `git pull`.
-FetchApi runs the pullers locally (changes latest/ in your working tree; commit or discard them).
#>
param(
    [switch]$NoRefresh,
    [switch]$FetchApi,
    [switch]$NoPredict,
    [switch]$Lan,
    [int]$Port = 8501
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"

if (-not (Test-Path $Py)) {
    Write-Host "Creating .venv and installing requirements-local.txt ..."
    python -m venv .venv
    & $Py -m pip install --upgrade pip | Out-Null
    & $Py -m pip install -r requirements-local.txt
}

if (-not $NoRefresh) {
    if ($FetchApi) {
        Write-Host "Pulling box scores and odds from the NHL API ..."
        & $Py src\data\apinhle\data_pull_box.py
        & $Py src\data\apinhle\data_proc_gameSummary.py
        & $Py src\data\apinhle\data_pull_box_odds.py
    } else {
        Write-Host "Pulling latest data from your fork (git pull --ff-only) ..."
        git pull --ff-only
        if ($LASTEXITCODE -ne 0) { Write-Warning "git pull failed (local changes or diverged branch); using existing data" }
    }
    # Safety net: team files from older pullers had shots/hits summed over ~3 players
    & $Py src\data\apinhle\repair_box_team.py
    Write-Host "Building dashboard tables (deploy\huggingface\staging_data) ..."
    & $Py deploy\huggingface\bootstrap_dataset.py --skip-upload | Select-String -Pattern "Error|Traceback|Skipping upload"
}

if (-not $NoPredict) {
    $today = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, "Eastern Standard Time").ToString("yyyy-MM-dd")
    Write-Host "Predicting slate for $today ..."
    & $Py packages\nhl_model\nhl_model\scripts\predict_tomorrow.py --date $today --out "outputs\predictions_$today.csv"
}

$env:RINKLYTICS_DATA_DIR = Join-Path $Root "deploy\huggingface\staging_data"
$address = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
Write-Host "Serving dashboard at http://localhost:$Port  (Ctrl+C to stop)"
& $Py -m streamlit run app\app.py --server.address $address --server.port $Port --server.headless true --browser.gatherUsageStats false
