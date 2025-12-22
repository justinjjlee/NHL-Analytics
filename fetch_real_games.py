import requests
import json

# Fetch schedule for today
url = 'https://api-web.nhle.com/v1/schedule/2025-12-22'
resp = requests.get(url, timeout=10)

if resp.status_code == 200:
    data = resp.json()
    print('Available keys:', list(data.keys()))
    print()
    
    if 'gameWeek' in data:
        week = data['gameWeek']
        print(f'Total game days in week: {len(week)}')
        print()
        
        for day_idx, game_day in enumerate(week[:3]):
            date = game_day.get('date')
            games = game_day.get('games', [])
            print(f'Date: {date} | Games: {len(games)}')
            
            if games:
                for game in games[:5]:
                    away = game['awayTeam']['commonName']['default']
                    home = game['homeTeam']['commonName']['default']
                    status = game['gameState']
                    away_score = game['awayTeam'].get('score')
                    home_score = game['homeTeam'].get('score')
                    print(f'  {away} @ {home} | Status: {status} | Score: {away_score}-{home_score}')
            print()
else:
    print(f'Error: Status {resp.status_code}')
