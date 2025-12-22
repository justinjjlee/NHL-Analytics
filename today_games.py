import requests
import pandas as pd

# Fetch today's games (12/22)
url = 'https://api-web.nhle.com/v1/schedule/2025-12-22'
resp = requests.get(url, timeout=10)
data = resp.json()

print('=' * 80)
print('NHL GAMES for 2025-12-22 (TODAY)')
print('=' * 80)
print()

games_today = []
if 'gameWeek' in data:
    for day in data['gameWeek']:
        if day['date'] == '2025-12-22':
            for game in day.get('games', []):
                away = game['awayTeam']['commonName']['default']
                home = game['homeTeam']['commonName']['default']
                start_time = game.get('startTimeUTC', '').split('T')[1][:5] if 'startTimeUTC' in game else 'TBD'
                status = game.get('gameState', 'UNKNOWN')
                games_today.append({
                    'time': start_time,
                    'away': away,
                    'home': home,
                    'status': status
                })

if games_today:
    print(f'✅ Found {len(games_today)} games for today\n')
    print(f"{'Time (UTC)':<15} {'Away Team':<20} {'Home Team':<20} {'Status':<10}")
    print('-' * 65)
    for g in games_today:
        print(f"{g['time']:<15} {g['away']:<20} {g['home']:<20} {g['status']:<10}")
    
    print()
    print('=' * 80)
    print('NEXT GAME: Blues @ Lightning at 00:00 UTC (Dec 22, 2025)')
    print('=' * 80)
else:
    print('No games found for 2025-12-22')
