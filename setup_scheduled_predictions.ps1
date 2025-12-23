# PowerShell script to create a scheduled task for daily NHL predictions
# Run this with admin privileges: powershell -ExecutionPolicy Bypass -File setup_scheduled_predictions.ps1

$taskName = "NHL_Daily_Predictions"
$taskDescription = "Run NHL game predictions every morning at 6 AM"
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $scriptPath ".venv\Scripts\python.exe"
$scriptToRun = Join-Path $scriptPath "scheduled_predictions.py"
$workingDir = $scriptPath

# Check if Python executable exists
if (-not (Test-Path $pythonExe)) {
    Write-Host "❌ Error: Python executable not found at $pythonExe" -ForegroundColor Red
    Write-Host "Make sure the virtual environment is set up: python -m venv .venv" -ForegroundColor Yellow
    exit 1
}

# Check if script exists
if (-not (Test-Path $scriptToRun)) {
    Write-Host "❌ Error: Script not found at $scriptToRun" -ForegroundColor Red
    exit 1
}

Write-Host "Setting up scheduled task: $taskName" -ForegroundColor Green
Write-Host "Time: 6:00 AM daily" -ForegroundColor Green
Write-Host "Script: $scriptToRun" -ForegroundColor Green
Write-Host ""

# Create trigger (6 AM daily)
$trigger = New-ScheduledTaskTrigger -Daily -At 6:00AM

# Create action (run Python script)
$action = New-ScheduledTaskAction `
    -Execute $pythonExe `
    -Argument $scriptToRun `
    -WorkingDirectory $workingDir

# Create task settings (run even if user not logged in, run with highest privileges)
$settings = New-ScheduledTaskSettingsSet `
    -RunOnlyIfNetworkAvailable `
    -StartWhenAvailable

# Register the task
try {
    # Remove existing task if it exists
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
        Write-Host "Removing existing task..." -ForegroundColor Yellow
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    }
    
    # Create new task
    Register-ScheduledTask `
        -TaskName $taskName `
        -Trigger $trigger `
        -Action $action `
        -Settings $settings `
        -Description $taskDescription `
        -Force | Out-Null
    
    Write-Host "✅ Task created successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Task Details:" -ForegroundColor Cyan
    Write-Host "  Name: $taskName" -ForegroundColor White
    Write-Host "  Schedule: Daily at 6:00 AM" -ForegroundColor White
    Write-Host "  Python: $pythonExe" -ForegroundColor White
    Write-Host "  Script: $scriptToRun" -ForegroundColor White
    Write-Host "  Logs: $workingDir\logs\" -ForegroundColor White
    Write-Host ""
    Write-Host "To view the task:" -ForegroundColor Yellow
    Write-Host "  Get-ScheduledTask -TaskName '$taskName' | Select-Object *" -ForegroundColor Gray
    Write-Host ""
    Write-Host "To manually run the task:" -ForegroundColor Yellow
    Write-Host "  Start-ScheduledTask -TaskName '$taskName'" -ForegroundColor Gray
    Write-Host ""
    Write-Host "To disable the task:" -ForegroundColor Yellow
    Write-Host "  Disable-ScheduledTask -TaskName '$taskName'" -ForegroundColor Gray
    Write-Host ""
    Write-Host "To remove the task:" -ForegroundColor Yellow
    Write-Host "  Unregister-ScheduledTask -TaskName '$taskName' -Confirm" -ForegroundColor Gray
    
} catch {
    Write-Host "❌ Error creating task: $_" -ForegroundColor Red
    exit 1
}
