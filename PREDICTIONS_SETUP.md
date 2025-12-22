# Prediction Workflow - Setup & Troubleshooting

## Current Status (Dec 22, 2025)

**Issue:** The NHL API (`statsapi.web.nhl.com`) is not accessible from this network.

**Solution:** A mock prediction script has been created for testing. Live predictions will work once network access is available.

---

## Mock Predictions (Testing Only)

To generate synthetic predictions for testing:

```bash
.\.venv\Scripts\python.exe mock_predictions.py
```

Output: `outputs/predictions_mock_2025-12-23.csv`

---

## Live Predictions (When Network is Available)

Once you can access the NHL API, run:

```bash
.\.venv\Scripts\python.exe packages/nhl_model/nhl_model/scripts/predict_tomorrow.py --date 2025-12-23
```

### What the prediction script does:

1. **Fetches historical games** from 2019-10-01 to the target date
2. **Separates** completed games (with scores) from future games
3. **Computes features** for completed games:
   - Elo ratings for each team
   - Rolling team statistics (goals for/against, win percentage)
   - Goalie performance metrics (optional)
4. **Trains XGBoost models** on historical data
5. **Generates predictions** for target date games:
   - Home team win probability
   - Expected total goals
   - Expected goal differential

### Output Format

CSV file with columns:
- `game_date`, `away_team`, `home_team`
- `pred_home_win_prob` (0.0-1.0)
- `pred_total_goals` (expected total goals in game)
- `pred_goal_diff` (expected score differential)
- Feature columns: Elo ratings, rolling stats, etc.

---

## Network Access Troubleshooting

The current network blocks `statsapi.web.nhl.com`. To enable live predictions:

### Option 1: Configure Proxy (if available)
```bash
pip install -r requirements.txt --proxy [user:passwd@]proxy.server:port
```

### Option 2: Use VPN
Connect to a VPN that allows NHL API access, then:
```bash
.\.venv\Scripts\python.exe packages/nhl_model/nhl_model/scripts/predict_tomorrow.py
```

### Option 3: Whitelist Domain
Ask network admin to whitelist `statsapi.web.nhl.com` for HTTPS traffic.

### Option 4: Alternative Data Source
Edit `packages/nhl_model/nhl_model/src/data.py` to use ESPN API or api-sports.io instead of NHL Stats API.

---

## Scheduling Daily Predictions

Once network access is available, set up automatic daily predictions:

### Windows Task Scheduler
```powershell
$action = New-ScheduledTaskAction -Execute ".\.venv\Scripts\python.exe" `
  -Argument "packages/nhl_model/nhl_model/scripts/predict_tomorrow.py" `
  -WorkingDirectory (Get-Location)

$trigger = New-ScheduledTaskTrigger -Daily -At 8:00AM

Register-ScheduledTask -Action $action -Trigger $trigger `
  -TaskName "NHL_Daily_Predictions" -Description "Run NHL game predictions daily"
```

### Python Scheduler
```bash
pip install schedule
python -c "
import schedule
import subprocess
schedule.every().day.at('08:00').do(
    subprocess.run, 
    ['.\.venv\Scripts\python.exe', 
     'packages/nhl_model/nhl_model/scripts/predict_tomorrow.py']
)
while True:
    schedule.run_pending()
"
```

---

## File Locations

- **Prediction script:** `packages/nhl_model/nhl_model/scripts/predict_tomorrow.py`
- **Mock script:** `mock_predictions.py`
- **Output directory:** `outputs/`
- **Model package:** `packages/nhl_model/nhl_model/src/`
  - Data fetching: `data.py`
  - Feature engineering: `features.py`
  - Models: `models.py`

---

## Next Steps

1. ✅ Mock predictions working (testing the pipeline)
2. ⏳ Resolve network access to NHL API
3. 🎯 Run live predictions once access is available
4. 📅 Schedule daily automated predictions
5. 📊 Integrate with analytics dashboard in `app/app.py`
