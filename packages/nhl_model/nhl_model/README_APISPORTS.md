Using api-sports.io endpoints (optional) ✅

You can configure the project to use api-sports.io endpoints for schedule and boxscore data. This is optional — if you don't configure api-sports, the code will continue to use the ESPN fallback.

Environment variables:
- APISPORTS_KEY: Your api-sports API key (required by most endpoints)
- APISPORTS_SCHEDULE_URL: Full URL for your schedule endpoint (e.g., https://api-sports.io/nhl/schedules)
- APISPORTS_BOXSCORE_URL: Full URL for boxscore / summary endpoint (e.g., https://api-sports.io/nhl/boxscore)

Behavior:
- If a schedule URL is configured and returns usable JSON, `fetch_schedule` will try it first and only fall back to ESPN if the response is missing expected containers.
- If a boxscore URL is configured, `fetch_boxscore` will call it first and then fall back to the ESPN summary endpoint on error.

PowerShell example (temporary for a session):

```powershell
$env:APISPORTS_KEY = 'your_key_here'
$env:APISPORTS_SCHEDULE_URL = 'https://api-sports.io/your/schedule/endpoint'
$env:APISPORTS_BOXSCORE_URL = 'https://api-sports.io/your/boxscore/endpoint'
python scripts/check_api.py
```

If the API returns 401 Unauthorized, check that your key is valid, that your subscription allows the requested endpoints, and that your environment (corporate proxies / firewalls) is not blocking outbound calls.
