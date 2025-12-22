"""
Run NHL predictions using the NHLE API (accessible on this network).
"""

import requests
import pandas as pd
from datetime import datetime
import sys

def fetch_nhle_games(target_date='2025-12-23'):
    """Fetch games from NHLE API for a target date."""
    url = f'https://api-web.nhle.com/v1/schedule/{target_date}'
    
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            print(f"ERROR: NHLE API returned {resp.status_code}")
            return None
        
        data = resp.json()
        games_list = []
        
        # Extract games from gameWeek
        if 'gameWeek' in data:
            for day in data['gameWeek']:
                if day['date'] == target_date:
                    for game in day.get('games', []):
                        away_team = game['awayTeam']['commonName']['default']
                        home_team = game['homeTeam']['commonName']['default']
                        start_time = game.get('startTimeUTC', '').split('T')[1] if 'startTimeUTC' in game else 'TBD'
                        status = game.get('gameState', 'UNKNOWN')
                        away_score = game['awayTeam'].get('score')
                        home_score = game['homeTeam'].get('score')
                        
                        games_list.append({
                            'id': game['id'],
                            'game_date': day['date'],
                            'start_time_utc': start_time,
                            'away_team': away_team,
                            'home_team': home_team,
                            'status': status,
                            'away_score': away_score,
                            'home_score': home_score,
                        })
        
        return pd.DataFrame(games_list) if games_list else None
        
    except Exception as e:
        print(f"ERROR fetching games: {type(e).__name__}: {e}")
        return None


def main():
    print("=" * 80)
    print("NHL GAMES & PREDICTIONS (12/23/2025)")
    print("=" * 80)
    print()
    
    # Fetch games
    games = fetch_nhle_games('2025-12-23')
    
    if games is None or len(games) == 0:
        print("No games found for 2025-12-23")
        sys.exit(1)
    
    print(f"✅ Found {len(games)} games for 2025-12-23")
    print()
    
    # Display games
    print("SCHEDULE:")
    print("-" * 80)
    print(f"{'Time (UTC)':<15} {'Away Team':<20} {'Home Team':<20} {'Status':<10}")
    print("-" * 80)
    
    for _, game in games.iterrows():
        time = game['start_time_utc'][:5] if pd.notna(game['start_time_utc']) else 'TBD'
        away = game['away_team'][:19]
        home = game['home_team'][:19]
        status = game['status']
        
        print(f"{time:<15} {away:<20} {home:<20} {status:<10}")
    
    print()
    print("=" * 80)
    print("NOTE: Live predictions require historical game scores to compute features.")
    print("Scores will be available after games complete (typically 1-2 hours after final).")
    print("Run predictions on 2025-12-24 to predict remaining games for that date.")
    print("=" * 80)


if __name__ == '__main__':
    main()
