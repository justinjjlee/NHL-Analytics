<#
Run the whole project locally: refresh data, rebuild the dashboard tables, predict today's slate,
and serve the Rinklytics dashboard at http://localhost:8501 (Model Predictions page included).

  .\run_local.ps1                 # git pull data from your fork, rebuild, predict, serve
  .\run_local.ps1 -FetchApi       # pull box scores / odds from the NHL API on this machine instead
  .\run_local.ps1 -NoRefresh      # just serve what is already built
  .\run_local.ps1 -Lan            # also reachable from other devices on your network
  .\run_local.ps1 -Port 8600
  .\run_local.ps1 -FastLLM        # Agent Zamboni on the 3B model (~15-20 s answers) instead of 7B (~30-40 s)
  .\run_local.ps1 -NoLLM          # Agent Zamboni without a model (deterministic answers only)
  .\run_local.ps1 -NoGoalieWatch  # don't recheck starting goalies every 30 min (outputs\goalie_watch.log)

The fork's GitHub Actions already commit fresh data daily, so the default refresh is `git pull`.
-FetchApi runs the pullers locally (changes latest/ in your working tree; commit or discard them).

Agent Zamboni uses a local Ollama install (portable, default E:\Ollama, models in E:\Ollama\models):
the server is started if needed, the `zamboni` model is created from dev\zamboni\Modelfile if missing,
and Zamboni runs in "brief" mode (short model summary over the verified deterministic answer).
#>
param(
    [switch]$NoRefresh,
    [switch]$FetchApi,
    [switch]$NoPredict,
    [switch]$Lan,
    [switch]$NoLLM,
    [switch]$FastLLM,
    [switch]$NoGoalieWatch,
    [string]$OllamaDir = "E:\Ollama",
    [int]$Port = 8501
)
# Windows PowerShell 5.1 turns any stderr output of a native program (e.g. Python warnings) into an
# error record; with "Stop" that aborts the script. Check $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
function Test-Step($label) { if ($LASTEXITCODE -ne 0) { Write-Warning "$label failed (exit $LASTEXITCODE); continuing with existing data" } }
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
        # The Actions bot commits data to main only; on a feature branch, `git pull` never sees it.
        $branch = (git rev-parse --abbrev-ref HEAD).Trim()
        if ($branch -ne "main") {
            Write-Host "On branch '$branch': merging the daily data from origin/main ..."
            git fetch origin main
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "git fetch origin main failed; using existing data"
            } else {
                git merge --no-edit origin/main
                if ($LASTEXITCODE -ne 0) {
                    git merge --abort 2>$null
                    Write-Warning "Merging origin/main into '$branch' failed (conflict or local changes in the way); using existing data. Resolve with: git merge origin/main"
                }
            }
        }
    }
    # Safety net: team files from older pullers had shots/hits summed over ~3 players
    & $Py -W ignore src\data\apinhle\repair_box_team.py
    Test-Step "repair_box_team"
    Write-Host "Building dashboard tables (deploy\huggingface\staging_data) ..."
    & $Py -W ignore deploy\huggingface\bootstrap_dataset.py --skip-upload 2>$null | Select-String -Pattern "Error|Traceback|Skipping upload"
    Test-Step "bootstrap_dataset"
}

if (-not $NoPredict) {
    $today = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, "Eastern Standard Time").ToString("yyyy-MM-dd")
    Write-Host "Predicting slate for $today ..."
    & $Py -W ignore packages\nhl_model\nhl_model\scripts\predict_tomorrow.py --date $today --out "outputs\predictions_$today.csv"
    Test-Step "predict_tomorrow"
    if (-not $NoGoalieWatch) {
        # Recheck Daily Faceoff + ESPN starters every 30 min until the last puck drop; re-run the slate on changes
        $watchState = Join-Path $Root "outputs\goalie_watch.json"
        $alive = $false
        if (Test-Path $watchState) {
            $w = Get-Content $watchState -Raw | ConvertFrom-Json
            if ($w.running -and $w.date -eq $today -and $w.pid) { $alive = [bool](Get-Process -Id $w.pid -ErrorAction SilentlyContinue) }
        }
        if ($alive) {
            Write-Host "Goalie watch already running (pid $($w.pid))"
        } else {
            Start-Process -FilePath $Py -ArgumentList "-W", "ignore", "packages\nhl_model\nhl_model\scripts\goalie_watch.py", "--date", $today `
                -WorkingDirectory $Root -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $Root "outputs\goalie_watch.log") -RedirectStandardError (Join-Path $Root "outputs\goalie_watch.err.log")
            Write-Host "Goalie watch started: checks every 30 min until the last game starts (outputs\goalie_watch.log)"
        }
    }
}

$env:LOCAL_STREAMLIT = "true"
$Ollama = Join-Path $OllamaDir "ollama.exe"
if (-not $NoLLM -and (Test-Path $Ollama)) {
    $env:OLLAMA_MODELS = Join-Path $OllamaDir "models"
    $env:OLLAMA_HOST = "127.0.0.1:11434"      # this PC only
    $env:OLLAMA_KEEP_ALIVE = "30m"            # keep the model in RAM between questions
    $up = $false
    try { Invoke-RestMethod "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; $up = $true } catch {}
    if (-not $up) {
        Write-Host "Starting Ollama ($Ollama) ..."
        Start-Process -FilePath $Ollama -ArgumentList "serve" -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $OllamaDir "serve.out.log") -RedirectStandardError (Join-Path $OllamaDir "serve.log")
        for ($i = 0; $i -lt 30 -and -not $up; $i++) {
            Start-Sleep -Seconds 1
            try { Invoke-RestMethod "http://127.0.0.1:11434/api/version" -TimeoutSec 2 | Out-Null; $up = $true } catch {}
        }
    }
    if ($up) {
        $model = if ($FastLLM) { "zamboni-fast" } else { "zamboni" }
        $modelfile = if ($FastLLM) { "dev\zamboni\Modelfile.fast" } else { "dev\zamboni\Modelfile" }
        $have = (Invoke-RestMethod "http://127.0.0.1:11434/api/tags").models.name
        if (-not ($have -contains "$($model):latest")) {
            Write-Host "Creating Ollama model '$model' from $modelfile (downloads the base model the first time) ..."
            & $Ollama create $model -f $modelfile
        }
        $env:ZAMBONI_LLM_URL = "http://127.0.0.1:11434/v1"
        $env:ZAMBONI_LLM_MODEL = $model
        $env:ZAMBONI_LLM_MODE = "brief"
        $env:ZAMBONI_LLM_TIMEOUT = "300"
        # Load the model into RAM in the background so the first question doesn't wait for it
        Start-Job -ScriptBlock { param($m) Invoke-RestMethod "http://127.0.0.1:11434/api/generate" -Method Post `
            -Body (@{ model = $m; keep_alive = "30m" } | ConvertTo-Json) -ContentType "application/json" -TimeoutSec 600 } `
            -ArgumentList $model | Out-Null
        Write-Host "Agent Zamboni: local model '$model' via Ollama (brief mode)"
    } else {
        Write-Warning "Ollama did not start; Agent Zamboni will use deterministic answers"
    }
} elseif (-not $NoLLM) {
    Write-Host "Ollama not found at $Ollama; Agent Zamboni will use deterministic answers (see -OllamaDir)"
}

$env:RINKLYTICS_DATA_DIR = Join-Path $Root "deploy\huggingface\staging_data"
$address = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
Write-Host "Serving dashboard at http://localhost:$Port  (Ctrl+C to stop)"
& $Py -m streamlit run app\app.py --server.address $address --server.port $Port --server.headless true --browser.gatherUsageStats false
