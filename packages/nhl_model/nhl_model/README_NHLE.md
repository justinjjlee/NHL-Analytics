NHLe integration (api-web.nhle.com) ✅

Background
--
The public NHLe base path at https://api-web.nhle.com/v1/ does not always expose friendly index endpoints (it may yield 404). To allow the project to use NHLe when available, we support configurable NHLe URLs and an optional API key.

Env vars
--
- `NHLE_BASE_URL` (optional): base URL for the NHLe API (defaults to https://api-web.nhle.com/v1)
- `NHLE_SCHEDULE_URL` (optional): full schedule endpoint (if the base path is not usable)
- `NHLE_BOXSCORE_URL` (optional): full boxscore endpoint (if the base path is not usable)
- `NHLE_KEY` (optional): API key to include as Bearer token in Authorization header

Usage (PowerShell example):

```powershell
$env:NHLE_KEY = 'your_key_here'
$env:NHLE_SCHEDULE_URL = 'https://api-web.nhle.com/your/schedule/path'
$env:NHLE_BOXSCORE_URL = 'https://api-web.nhle.com/your/boxscore/path'
python scripts/check_api.py
```

If the NHLe schedule or boxscore endpoints are not known, run `python scripts/check_api.py` and look at the NHLe diagnostic output; if underlying endpoints are returning 404, set the specific `NHLE_*_URL` variables with the correct paths.

If you'd like, share the exact NHLe endpoint(s) you have access to or a small example response and I will map it directly into the internal schedule & boxscore parsers so the integration is seamless.

Canonical endpoints (from community documentation):

- Schedule (per-date): `GET https://api-web.nhle.com/v1/schedule/{date}` where `{date}` is `YYYY-MM-DD` (also `GET /v1/schedule/now`).
- Boxscore: `GET https://api-web.nhle.com/v1/gamecenter/{game-id}/boxscore` (also `GET /v1/game/{id}/boxscore` may exist).
- Helpful mapping endpoint: `GET https://api-web.nhle.com/v1/meta/game/{game-id}` can return meta information that helps map between different game id schemes.

Our code will now attempt the documented `gamecenter` boxscore path first, consult the `meta/game` endpoint for alternate ids if necessary, and finally fall back to legacy `/game/{id}/boxscore` when available.
