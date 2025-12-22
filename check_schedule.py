import requests
import json

url = "https://statsapi.web.nhl.com/api/v1/schedule"
params = {"startDate": "2025-12-22", "endDate": "2025-12-22"}

resp = requests.get(url, params=params, timeout=10)
data = resp.json()

print(f"Status: {resp.status_code}")
print(f"Date blocks: {len(data.get('dates', []))}")

for date_block in data.get('dates', []):
    games = date_block.get('games', [])
    print(f"\nDate: {date_block.get('date')}, Games: {len(games)}")
    for game in games:
        away = game['teams']['away']['team']['name']
        home = game['teams']['home']['team']['name']
        dt = game.get('gameDate')
        print(f"  {dt}: {away} @ {home}")
