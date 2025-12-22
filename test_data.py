#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from packages.nhl_model.nhl_model.src.data import fetch_schedule
import pandas as pd

# Fetch schedule with some historical data
schedule = fetch_schedule('2025-12-01', '2025-12-22')
print(f'Total games fetched: {len(schedule)}')

# Check for historical games (with scores)
has_scores = schedule[schedule['home_score'].notna() & schedule['away_score'].notna()]
print(f'Games with scores (historical): {len(has_scores)}')
print(f'Games without scores (future): {len(schedule) - len(has_scores)}')

if len(has_scores) > 0:
    print('\nFirst few historical games:')
    print(has_scores[['game_date', 'home_team', 'away_team', 'home_score', 'away_score']].head())
else:
    print('\nNo historical games found')
