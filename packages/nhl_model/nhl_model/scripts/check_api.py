"""Quick utility to check connectivity to ESPN endpoints and show helpful errors.

Run: python -m scripts.check_api
"""
import sys
import logging
from datetime import datetime

from src.http import get_session

def check_scoreboard(date_str: str):
    session = get_session()
    url = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
    try:
        resp = session.get(url, params={"dates": date_str}, timeout=15)
        print(f"Scoreboard {date_str}: status={resp.status_code}")
        if resp.status_code == 401:
            print("Received 401 Unauthorized. Possible causes:")
            print(" - Network/proxy or corporate firewall blocking the request")
            print(" - ESPN is returning unauthorized responses (could be geo/referer/user-agent sensitive)")
            print("Try: run 'python scripts/check_api.py' on the host, set HTTP proxy env vars, or adjust headers in src/http.py to mimic your environment.")
            return 1
        data = resp.json()
        print("events:", len(data.get("events", [])))
        return 0
    except Exception as e:
        logging.exception("Error checking scoreboard: %s", e)
        return 2


def check_apisports():
    """Check configured api-sports endpoints if environment variables are set."""
    import os
    key = os.environ.get("APISPORTS_KEY")
    schedule_url = os.environ.get("APISPORTS_SCHEDULE_URL")
    box_url = os.environ.get("APISPORTS_BOXSCORE_URL")
    if not key and not schedule_url and not box_url:
        print("api-sports not configured (set APISPORTS_KEY and APISPORTS_*_URL to enable).")
        return 0
    print("api-sports configuration detected:")
    print("  APISPORTS_KEY:", "SET" if key else "NOT SET")
    if schedule_url:
        print("  Schedule URL:", schedule_url)
        try:
            from src.apisports import fetch_schedule_from_api_sports
            r = fetch_schedule_from_api_sports({"date": "20251215"})
            if r is None:
                print("  Schedule endpoint returned None (401 or error). Check APISPORTS_KEY and URL.")
            else:
                print("  Schedule endpoint returned data keys:", list(r.keys()) if isinstance(r, dict) else type(r))
        except Exception:
            print("  Error calling schedule endpoint")
    if box_url:
        print("  Boxscore URL:", box_url)
        try:
            from src.apisports import fetch_boxscore_from_api_sports
            r = fetch_boxscore_from_api_sports({"event": 401802863})
            if r is None:
                print("  Boxscore endpoint returned None (401 or error). Check APISPORTS_KEY and URL.")
            else:
                print("  Boxscore endpoint returned data keys:", list(r.keys()) if isinstance(r, dict) else type(r))
        except Exception:
            print("  Error calling boxscore endpoint")
    return 0


def check_nhle():
    """Check basic reachability of the NHLe endpoints (api-web.nhle.com)."""
    try:
        from src.nhl_api import fetch_schedule_nhle, fetch_boxscore_nhle
        print("Checking NHLe endpoints...")
        s = fetch_schedule_nhle("2025-12-14", "2025-12-15")
        if s is None:
            print("NHLe schedule: no response or auth error (None)")
        else:
            print("NHLe schedule: OK, keys:", list(s.keys()) if isinstance(s, dict) else type(s))
        b = fetch_boxscore_nhle(401802863)
        if b is None:
            print("NHLe boxscore: no response, 401, or not found")
        else:
            print("NHLe boxscore: OK, keys:", list(b.keys()) if isinstance(b, dict) else type(b))
    except Exception as e:
        print("Error checking NHLe endpoints:", e)
    return 0


def check_nhl_stats():
    """Check reachability for the NHL Stats API (api.nhle.com/stats/rest)."""
    try:
        from src.nhl_stats import fetch_game_nhl_stats, fetch_schedule_nhl_stats
        print("Checking NHL Stats API endpoints...")
        g = fetch_game_nhl_stats(2023020204)
        if g is None:
            print("NHL Stats API game: no response or auth error (None)")
        else:
            print("NHL Stats API game: OK, type:", type(g))
        s = fetch_schedule_nhl_stats("2025-12-14", "2025-12-15")
        if s is None:
            print("NHL Stats API schedule: no response or auth error (None)")
        else:
            print("NHL Stats API schedule: OK, keys:", list(s.keys()) if isinstance(s, dict) else type(s))
    except Exception as e:
        print("Error checking NHL Stats API endpoints:", e)
    return 0


def check_nhle_env():
    import os
    print("NHLe env vars:")
    print("  NHLE_BASE_URL:", os.environ.get("NHLE_BASE_URL", "(default)") )
    print("  NHLE_SCHEDULE_URL:", os.environ.get("NHLE_SCHEDULE_URL", "(not set)"))
    print("  NHLE_BOXSCORE_URL:", os.environ.get("NHLE_BOXSCORE_URL", "(not set)"))
    print("  NHLE_KEY:", "SET" if os.environ.get("NHLE_KEY") else "(not set)")
    return 0


if __name__ == '__main__':
    import sys
    d = datetime.utcnow().strftime("%Y%m%d")
    rc = check_scoreboard(d)
    rc2 = check_apisports()
    rc3 = check_nhle()
    rc4 = check_nhl_stats()
    check_nhle_env()
    sys.exit(rc or rc2 or rc3 or rc4)
