#!/usr/bin/env python
"""
Run NHL predictions for today's games and fetch betting odds.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

# Add packages to path
sys.path.insert(0, str(Path(__file__).parent))

from packages.nhl_model.nhl_model.src.data import fetch_schedule

def main():
    today = datetime.now().date()
    tomorrow = today + timedelta(days=1)
    
    print(f"\n{'='*80}")
    print(f"NHL GAMES & DATA for {today}")
    print(f"{'='*80}\n")
    
    # Fetch schedule for today and tomorrow
    print(f"Fetching schedule from {today} to {tomorrow}...")
    schedule = fetch_schedule(str(today), str(tomorrow))
    
    if schedule is None or len(schedule) == 0:
        print("❌ No games found for today/tomorrow.")
        return
    
    print(f"✅ Found {len(schedule)} games\n")
    
    # Filter for today's games
    today_games = schedule[schedule['game_date'].dt.date == today]
    
    if len(today_games) == 0:
        print(f"⚠️  No games scheduled for {today}.")
        print(f"✅ Found {len(schedule)} games scheduled for {tomorrow}:\n")
        games_to_show = schedule
    else:
        print(f"✅ Games for TODAY ({today}):\n")
        games_to_show = today_games
    
    # Display games and available data
    print(f"{'Time':<20} {'Away Team':<15} {'Home Team':<15} {'Status/Score':<20}")
    print("-" * 70)
    
    for idx, game in games_to_show.iterrows():
        game_date = game['game_date']
        home = game['home_team']
        away = game['away_team']
        home_score = game.get('home_score')
        away_score = game.get('away_score')
        
        time_str = game_date.strftime('%Y-%m-%d %H:%M')
        
        # Build status/score string
        if pd.notna(home_score) and pd.notna(away_score):
            status = f"Final: {away_score}-{home_score}"
        else:
            status = "Scheduled"
        
        print(f"{time_str:<20} {away:<15} {home:<15} {status:<20}")
    
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()
