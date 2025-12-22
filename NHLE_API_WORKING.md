# ✅ NHL Predictions Setup - NHLE API Working!

## Summary

**Good news:** The unofficial NHLE API (`api-web.nhle.com`) is accessible on your network and provides real-time NHL game data!

- ✅ **Today's Games (Dec 22, 2025):** 4 games
  - Blues @ Lightning (00:00 UTC)
  - Canucks @ Flyers (00:30 UTC)
  - Kraken @ Ducks (03:00 UTC)
  - Blue Jackets @ Kings (03:00 UTC)

- ✅ **Tomorrow's Games (Dec 23, 2025):** 13 games
  - Penguins @ Maple Leafs (21:00 UTC)
  - Stars @ Red Wings (23:30 UTC)
  - + 11 more games throughout the day

---

## Scripts Created

### 1. **today_games.py** - Show Today's Games
```bash
.\.venv\Scripts\python.exe today_games.py
```
Displays all 4 games scheduled for 2025-12-22.

### 2. **show_games_nhle.py** - Show Tomorrow's Games
```bash
.\.venv\Scripts\python.exe show_games_nhle.py
```
Displays all 13 games scheduled for 2025-12-23.

### 3. **mock_predictions.py** - Generate Synthetic Predictions
```bash
.\.venv\Scripts\python.exe mock_predictions.py
```
Generates test predictions with synthetic data (for pipeline testing).

---

## Next Steps: Live Predictions

To generate **live predictions** once game scores are available:

### Step 1: Modify the prediction script to use NHLE API
The existing `predict_tomorrow.py` script will need to be updated to use the NHLE API instead of the blocked statsapi endpoint.

### Step 2: Wait for Game Scores
- Games scheduled for 12/22 will have scores available 1-2 hours after they complete
- Once Dec 22 scores are in, run predictions for Dec 23 games

### Step 3: Run Prediction
```bash
.\.venv\Scripts\python.exe packages/nhl_model/nhl_model/scripts/predict_tomorrow.py --date 2025-12-23
```

**Output:** CSV with predictions for all Dec 23 games including:
- Home team win probability
- Expected total goals
- Expected goal differential
- Team statistics and Elo ratings

---

## NHLE API Details

**Base URL:** `https://api-web.nhle.com/v1/`

**Key Endpoints:**
- `/schedule/{YYYY-MM-DD}` - Get games for a specific date
- Returns: gameWeek array with daily games

**Data Available:**
- Team names, venues, start times
- Game state (FUT=Future, LIVE, FINAL, POSTPONED)
- Scores (when available)
- TV broadcasts
- Game IDs

**Response Format Example:**
```python
{
  'gameWeek': [
    {
      'date': '2025-12-22',
      'numberOfGames': 4,
      'games': [
        {
          'id': 2025020555,
          'awayTeam': {'commonName': {'default': 'Blues'}},
          'homeTeam': {'commonName': {'default': 'Lightning'}},
          'startTimeUTC': '2025-12-22T00:00:00Z',
          'gameState': 'FUT',  # FUT, LIVE, FINAL
          'awayTeam': {'score': None},  # Populated when game completes
          'homeTeam': {'score': None}
        },
        ...
      ]
    }
  ]
}
```

---

## Files in Workspace

- **today_games.py** - Display today's games
- **show_games_nhle.py** - Display tomorrow's games
- **mock_predictions.py** - Generate mock predictions
- **predict_with_nhle.py** - Prediction script (in development)
- **PREDICTIONS_SETUP.md** - Troubleshooting guide
- **packages/nhl_model/nhl_model/src/nhl_api.py** - NHLE API wrapper (existing code)

---

## Timeline for Live Predictions

| Time | Status | Action |
|------|--------|--------|
| 2025-12-22 00:00 | Games start | Monitor for scores |
| 2025-12-22 02:00-03:00 | Games finishing | Blues@Lightning, Canucks@Flyers complete |
| 2025-12-22 06:00+ | All scores available | Can run predictions for 12/23 |
| 2025-12-23 21:00+ | Next day games | Update predictions for remaining games |

---

## Working Scripts

```bash
# Show today's games
.\.venv\Scripts\python.exe today_games.py

# Show tomorrow's games
.\.venv\Scripts\python.exe show_games_nhle.py

# Generate test predictions
.\.venv\Scripts\python.exe mock_predictions.py
```

---

## Next Actions

1. **Monitor game scores** - Check when Dec 22 games complete
2. **Update predict_tomorrow.py** - Modify to use NHLE API
3. **Run live predictions** - Once scores are available
4. **Set up scheduler** - Automate daily predictions

---

*Last updated: 2025-12-22*  
*API Status: ✅ Working (NHLE)*  
*Blocked API: ❌ statsapi.web.nhl.com*
