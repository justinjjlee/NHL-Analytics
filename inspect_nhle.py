import requests
import json

# Fetch to understand the exact structure
url = 'https://api-web.nhle.com/v1/schedule/2025-12-23'
resp = requests.get(url, timeout=10)

if resp.status_code == 200:
    data = resp.json()
    
    # Show the structure
    print("Top-level keys:", list(data.keys()))
    print()
    
    if 'gameWeek' in data:
        week = data['gameWeek']
        print(f"Game week type: {type(week)}, length: {len(week)}")
        
        if len(week) > 0:
            day = week[0]
            print(f"\nFirst day type: {type(day)}")
            print(f"First day keys: {list(day.keys())}")
            print(f"First day date: {day.get('date')}")
            
            games = day.get('games', [])
            print(f"Games on first day: {len(games)}")
            
            if len(games) > 0:
                game = games[0]
                print(f"\nFirst game keys: {list(game.keys())}")
                print(f"Game structure:")
                print(json.dumps(game, indent=2, default=str)[:1000])
else:
    print(f"Error: {resp.status_code}")
