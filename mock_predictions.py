"""
Mock prediction script for testing when NHL API is not accessible.
Demonstrates the prediction workflow with synthetic data.

Usage: python mock_predictions.py
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_mock_predictions(date_str='2025-12-23', num_games=6):
    """Generate mock predictions for testing when API is inaccessible."""
    
    target_date = pd.to_datetime(date_str)
    
    # Sample teams
    teams = ['Blues', 'Lightning', 'Canucks', 'Flyers', 'Kraken', 'Ducks', 
             'Blue Jackets', 'Kings', 'Penguins', 'Maple Leafs', 'Stars', 'Red Wings']
    
    # Generate mock games
    games = []
    for i in range(num_games):
        away_team = teams[i * 2 % len(teams)]
        home_team = teams[(i * 2 + 1) % len(teams)]
        
        # Random game times throughout the day
        hour = np.random.choice([0, 1, 2, 3, 19, 20, 21, 22, 23])
        minute = np.random.choice([0, 30])
        game_time = target_date.replace(hour=hour, minute=minute)
        
        games.append({
            'game_date': game_time,
            'away_team': away_team,
            'home_team': home_team,
            'elo_home': 1500 + np.random.randn() * 50,
            'elo_away': 1500 + np.random.randn() * 50,
            'pred_home_win_prob': np.random.uniform(0.3, 0.7),
            'pred_total_goals': np.random.uniform(4, 8),
            'pred_goal_diff': np.random.uniform(-2, 2),
        })
    
    df = pd.DataFrame(games)
    return df

def main():
    print("=" * 80)
    print("NHL PREDICTIONS (MOCK DATA - NHL API NOT ACCESSIBLE)")
    print("=" * 80)
    print()
    
    # Generate predictions
    predictions = generate_mock_predictions('2025-12-23', num_games=6)
    
    # Display results
    print(f"Generated {len(predictions)} mock predictions for 2025-12-23")
    print()
    
    # Format for display
    display_cols = ['game_date', 'away_team', 'home_team', 'pred_home_win_prob', 'pred_total_goals']
    display_df = predictions[display_cols].copy()
    display_df['game_date'] = display_df['game_date'].dt.strftime('%H:%M')
    display_df['pred_home_win_prob'] = (display_df['pred_home_win_prob'] * 100).round(1).astype(str) + '%'
    display_df['pred_total_goals'] = display_df['pred_total_goals'].round(1)
    
    display_df.columns = ['Time', 'Away', 'Home', 'Home Win %', 'Total Goals']
    
    print(display_df.to_string(index=False))
    print()
    
    # Save to file
    import os
    os.makedirs('outputs', exist_ok=True)
    output_file = 'outputs/predictions_mock_2025-12-23.csv'
    predictions.to_csv(output_file, index=False)
    print(f"✅ Saved mock predictions to {output_file}")
    print()
    print("NOTE: These are synthetic predictions for testing only.")
    print("Live predictions require access to the NHL API (statsapi.web.nhl.com).")
    print("Once network access is available, run: python packages/nhl_model/nhl_model/scripts/predict_tomorrow.py")

if __name__ == '__main__':
    main()
