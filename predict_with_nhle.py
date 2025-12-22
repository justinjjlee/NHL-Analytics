"""
Run predictions using the NHLE API which is accessible on this network.
This bypasses the blocked statsapi.web.nhl.com.
"""

import sys
sys.path.insert(0, 'packages/nhl_model/nhl_model')

from src.nhl_api import fetch_schedule_nhle
import pandas as pd
from datetime import datetime, timedelta

def main():
    target_date = pd.Timestamp('2025-12-23')
    start_date = '2019-10-01'
    end_date = target_date.strftime('%Y-%m-%d')
    
    print("=" * 80)
    print("NHL PREDICTIONS (Using NHLE API)")
    print("=" * 80)
    print()
    print(f"Fetching schedule from {start_date} to {end_date}")
    
    # Fetch using NHLE API
    try:
        schedule_data = fetch_schedule_nhle(start_date, end_date)
        
        if schedule_data is None:
            print("ERROR: Could not fetch schedule from NHLE API")
            sys.exit(1)
        
        # Extract games from the NHLE response
        if 'dates' in schedule_data:
            # Convert to DataFrame similar to statsapi format
            rows = []
            for date_block in schedule_data['dates']:
                for game in date_block.get('games', []):
                    rows.append({
                        'game_pk': game.get('id'),
                        'game_date': game.get('gameDate'),
                        'status': game.get('status', {}).get('state'),
                        'home_team': game.get('homeTeam', {}).get('name'),
                        'away_team': game.get('awayTeam', {}).get('name'),
                        'home_score': game.get('homeTeam', {}).get('score'),
                        'away_score': game.get('awayTeam', {}).get('score'),
                    })
            
            df = pd.DataFrame(rows)
            print(f"✅ Fetched {len(df)} games")
            
            # Show today's games
            today = pd.Timestamp('2025-12-23')
            today_games = df[pd.to_datetime(df['game_date']).dt.date == today.date()]
            
            print(f"\nGames for {today.date()}:")
            if len(today_games) > 0:
                for _, game in today_games.iterrows():
                    print(f"  {game['away_team']} @ {game['home_team']} | Status: {game['status']}")
            else:
                print("  No games scheduled")
        else:
            print("ERROR: Unexpected NHLE API response format")
            print(schedule_data.keys())
            
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
