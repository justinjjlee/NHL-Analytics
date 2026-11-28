"""Helpers for calling the NHL Enterprise API at api-web.nhle.com/v1

This is optional and only used when reachable. We make conservative calls and
return parsed JSON or None on errors so callers can fall back to ESPN or other sources.
"""
import logging
import os
from .http import get_session

# Allow overriding NHLe URLs and optional key via env vars so users can point to the
# exact endpoint they have access to (some hosts don't expose friendly index endpoints).
BASE = os.environ.get("NHLE_BASE_URL", "https://api-web.nhle.com/v1")
NHLE_SCHEDULE_URL = os.environ.get("NHLE_SCHEDULE_URL")
NHLE_BOXSCORE_URL = os.environ.get("NHLE_BOXSCORE_URL")
NHLE_KEY = os.environ.get("NHLE_KEY")


def _adapt_nhle_game(g: dict, gid) -> dict:
    """Map an NHLe gameWeek game to the statsapi-like shape data.fetch_schedule expects.

    Team key is the tri-code (e.g. "BOS"), matching latest/box/*.csv so models trained on
    the repo's data and on the live API share team identities.
    """
    away, home = g.get("awayTeam") or {}, g.get("homeTeam") or {}
    final = g.get("gameState") in ("FINAL", "OFF")
    side = lambda t: {"team": {"id": t.get("id"), "name": t.get("abbrev")},
                      "score": t.get("score") if final else None}
    return {
        "gamePk": gid,
        "gameDate": g.get("startTimeUTC"),
        "gameType": g.get("gameType"),
        "periodEnding": (g.get("gameOutcome") or {}).get("lastPeriodType"),
        "status": {"detailedState": g.get("gameState") or g.get("gameScheduleState")},
        "teams": {"away": side(away), "home": side(home)},
    }


def fetch_schedule_nhle(start_date: str, end_date: str) -> dict:
    """Call NHLe schedule endpoint for a date range and return JSON dict or None."""
    try:
        session = get_session()
        if NHLE_SCHEDULE_URL:
            # User provided a custom schedule URL which may accept start/end params
            url = NHLE_SCHEDULE_URL
            params = {"startDate": start_date, "endDate": end_date}
            if NHLE_KEY:
                session.headers.update({"Authorization": f"Bearer {NHLE_KEY}"})
            resp = session.get(url, params=params, timeout=20)
        else:
            # The documented NHLe schedule endpoint is /v1/schedule/{date} (one date at a time)
            # We'll iterate dates in the range and merge results into a familiar container
            import datetime as _dt
            s = _dt.datetime.fromisoformat(start_date)
            e = _dt.datetime.fromisoformat(end_date)
            combined = {"dates": []}
            seen = set()
            cur = s
            while cur <= e:
                datestr = cur.strftime("%Y-%m-%d")
                week_parsed = False
                url = f"{BASE}/schedule/{datestr}"
                if NHLE_KEY:
                    session.headers.update({"Authorization": f"Bearer {NHLE_KEY}"})
                resp = session.get(url, timeout=20)
                if resp.status_code == 401:
                    logging.error("401 Unauthorized when calling NHLe schedule for %s", datestr)
                    return None
                if resp.status_code == 404:
                    # No schedule published for this date — skip and continue
                    logging.debug("NHLe schedule not found for %s (404)", datestr)
                    cur = cur + _dt.timedelta(days=1)
                    continue
                resp.raise_for_status()
                try:
                    body = resp.json()
                    # If this looks like the NHLe documented schedule (gameWeek -> games)
                    if isinstance(body, dict) and body.get("gameWeek"):
                        # One call returns a whole week: keep only dates in range, each game once,
                        # regular season + playoffs only (preseason/all-star skew ratings).
                        for gw in body.get("gameWeek", []):
                            date_key = gw.get("date") or datestr
                            if not (start_date <= date_key <= end_date):
                                continue
                            games = []
                            for g in gw.get("games", []):
                                gid = g.get("id") or g.get("gameId") or g.get("gamePk")
                                if gid in seen or g.get("gameType") not in (2, 3):
                                    continue
                                seen.add(gid)
                                games.append(_adapt_nhle_game(g, gid))
                            combined["dates"].append({"date": date_key, "games": games})
                        week_parsed = True
                    # If it already looks like the NHL Stats API schedule, merge dates
                    elif isinstance(body, dict) and body.get("dates"):
                        combined["dates"].extend(body.get("dates"))
                    else:
                        # Unknown structure: append raw body so callers can inspect
                        combined["dates"].append({"date": datestr, "games": [body]})
                except Exception:
                    logging.exception("Failed to decode JSON from NHLe schedule for %s", datestr)
                cur = cur + _dt.timedelta(days=7 if week_parsed else 1)
            resp = None
            # return combined even if empty — callers will fall back if needed
            return combined
        if resp.status_code == 401:
            logging.error("401 Unauthorized when calling NHLe schedule")
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logging.exception("Error fetching NHLe schedule: %s", e)
        return None


def fetch_boxscore_nhle(game_pk: int) -> dict:
    """Call NHLe game/boxscore endpoint and return JSON dict or None."""
    try:
        session = get_session()
        if NHLE_BOXSCORE_URL:
            url = NHLE_BOXSCORE_URL
            params = {"event": game_pk}
            if NHLE_KEY:
                session.headers.update({"Authorization": f"Bearer {NHLE_KEY}"})
            resp = session.get(url, params=params, timeout=20)
        else:
            # Try documented gamecenter boxscore endpoint first
            tried = []
            def _try_url(u, params=None):
                if NHLE_KEY:
                    session.headers.update({"Authorization": f"Bearer {NHLE_KEY}"})
                try:
                    r = session.get(u, params=params, timeout=20)
                    tried.append((u, r.status_code))
                    return r
                except Exception as e:
                    logging.debug("Error calling %s: %s", u, e)
                    tried.append((u, str(e)))
                    return None

            url1 = f"{BASE}/gamecenter/{game_pk}/boxscore"
            resp = _try_url(url1)
            if resp is None or resp.status_code == 404:
                # Try to resolve alternate game id via the meta endpoint
                meta_url = f"{BASE}/meta/game/{game_pk}"
                meta = _try_url(meta_url)
                alt_id = None
                if meta is not None and getattr(meta, 'status_code', None) == 200:
                    try:
                        meta_json = meta.json()
                        # Look for fields that might contain alternate ids (gameId, gamePk, id)
                        def _find_id(obj):
                            if isinstance(obj, dict):
                                for k, v in obj.items():
                                    if k.lower() in ('gameid', 'game_id', 'gamepk', 'game_pk', 'id') and isinstance(v, (int, str)):
                                        return str(v)
                                    if isinstance(v, (dict, list)):
                                        found = _find_id(v)
                                        if found:
                                            return found
                            if isinstance(obj, list):
                                for e in obj:
                                    found = _find_id(e)
                                    if found:
                                        return found
                            return None
                        alt_id = _find_id(meta_json)
                    except Exception:
                        logging.exception("Failed to parse meta response for game %s", game_pk)
                if alt_id:
                    url2 = f"{BASE}/gamecenter/{alt_id}/boxscore"
                    resp = _try_url(url2)
            if resp is None or resp.status_code == 404:
                # fallback: try older /game/{id}/boxscore path
                url3 = f"{BASE}/game/{game_pk}/boxscore"
                resp = _try_url(url3)
            # If still None, report what we tried
            if resp is None:
                logging.debug("NHLe boxscore attempts: %s", tried)
                return None
        if resp.status_code == 401:
            logging.error("401 Unauthorized when calling NHLe boxscore for %s", game_pk)
            return None
        if resp.status_code == 404:
            # the endpoint path may differ for some releases; caller should fallback
            logging.debug("NHLe boxscore not found for %s (404)", game_pk)
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logging.exception("Error fetching NHLe boxscore for %s: %s", game_pk, e)
        return None
