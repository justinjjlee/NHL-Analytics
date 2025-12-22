import requests

url = 'https://statsapi.web.nhl.com/api/v1/schedule'
params = {'startDate': '2025-12-20', 'endDate': '2025-12-23'}

resp = requests.get(url, params=params, timeout=10)
data = resp.json()

print(f"Response has {len(data['dates'])} date blocks")
for date_block in data['dates']:
    games = date_block['games']
    print(f"  {date_block['date']}: {len(games)} games")
    for game in games[:2]:
        away_score = game['teams']['away'].get('score')
        home_score = game['teams']['home'].get('score')
        status = game['status']['detailedState']
        away = game['teams']['away']['team']['name']
        home = game['teams']['home']['team']['name']
        print(f"    {away} @ {home}: {status} | Score: {away_score}-{home_score}")
