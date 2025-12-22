NHL Stats API (api.nhle.com/stats/rest)

Background
--
The NHL Stats API (https://api.nhle.com/stats/rest) is a separate REST-style API that uses a language prefix (e.g., `/en/`). It is distinct from the NHL Web API (api-web.nhle.com) and may not be reachable from all environments.

Env vars
--
- `NHL_STATS_BASE` (optional): base URL for the API (defaults to https://api.nhle.com/stats/rest)
- `NHL_STATS_LANG` (optional): language prefix (defaults to `en`)

Notes
--
- The Stats API often expects `cayenneExp` style filters (e.g., `cayenneExp=gameDate>=...`).
- The project implements `src/nhl_stats.py` which attempts a few common query forms for game and schedule lookups and returns `None` on 401/404 or other errors so callers can fall back to other sources.

If you have direct access to a Stats API endpoint or example responses, share them and I will add tighter mapping and tests.
