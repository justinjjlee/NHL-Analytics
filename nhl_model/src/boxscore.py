import requests
import logging
from .http import get_session
from .apisports import fetch_boxscore_from_api_sports
from .nhl_api import fetch_boxscore_nhle
from .nhl_stats import fetch_game_nhl_stats
import json
import os
from datetime import datetime
from typing import Optional, Tuple, Dict

API_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(kind: str, key: str) -> str:
    safe = f"{kind}_{key}.json"
    return os.path.join(CACHE_DIR, safe)


def fetch_boxscore(game_pk: int, use_cache: bool = True) -> Optional[dict]:
    """Fetch ESPN summary (includes boxscore) for a given game_pk (event id).

    Caches responses to avoid repeating network calls in one-off runs.
    """
    path = _cache_path("boxscore", str(game_pk))
    if use_cache and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf8") as f:
                return json.load(f)
        except Exception:
            pass

    try:
        # Try NHL Stats API (api.nhle.com/stats/rest) first if reachable
        nhl_stats_data = fetch_game_nhl_stats(game_pk)
        if nhl_stats_data is not None:
            # If the stats API returned something that looks like a game/boxscore payload
            # we return it for callers to consume. If it is present but not in a usable
            # shape, log and continue to NHLe / api-sports / ESPN fallbacks.
            # Heuristics: look for top-level 'game' or 'gamePk' or 'players' keys
            if isinstance(nhl_stats_data, dict) and any(k in nhl_stats_data for k in ("gameId", "gamePk", "players", "game")):
                data = nhl_stats_data
            else:
                logging.debug("NHL Stats API returned data but shape is unexpected; falling back")
        else:
            # Try NHLe endpoint first (if available)
            nhl_data = fetch_boxscore_nhle(game_pk)
            if nhl_data is not None:
                data = nhl_data
            else:
                nhl_data = None
                data = None
        if nhl_stats_data is None and nhl_data is None:
            # proceed to api-sports and ESPN
            api_resp = fetch_boxscore_from_api_sports({"event": game_pk, "game_pk": game_pk})
            if api_resp is not None:
                data = api_resp
            else:
                session = get_session()
                resp = session.get(API_SUMMARY, params={"event": game_pk}, timeout=30)
                # Surface a clearer error for 401 Unauthorized which some hosts return
                if resp.status_code == 401:
                    logging.error("401 Unauthorized when fetching ESPN summary for game %s", game_pk)
                    resp.raise_for_status()
                data = resp.json()
        # save cache
        try:
            with open(path, "w", encoding="utf8") as f:
                json.dump(data, f)
        except Exception:
            pass
        return data
    except requests.HTTPError as e:
        # If unauthorized or other HTTP errors occurred, log and return None
        logging.exception("HTTP error when fetching boxscore for %s: %s", game_pk, e)
        return None
    except Exception as e:
        logging.exception("Unexpected error when fetching boxscore for %s: %s", game_pk, e)
        return None


def get_starting_goalies(game_pk: int) -> Tuple[Optional[int], Optional[int]]:
    """Return (home_goalie_id, away_goalie_id). IDs are ESPN player ids (int) or None."""
    data = fetch_boxscore(game_pk)
    if not data:
        return (None, None)

    try:
        events = data.get("events", [])
        if not events:
            # older response structure uses top-level event
            event = data
        else:
            event = events[0]
        comp = event.get("competitions", [])[0]
        box = comp.get("boxscore") or comp.get("boxscoreSummary") or comp.get("boxscore")
        if not box:
            # some summaries embed player stats under 'boxscore' => 'teams'
            box = comp.get("boxscore")

        home_id = None
        away_id = None
        teams = box.get("teams", []) if box else comp.get("competitors", [])
        # Loop through teams and find goalie(s)
        for t in teams:
            team_loc = t.get("homeAway")
            players = t.get("players") or []
            goalie_id = None
            # prefer players where position.abbreviation == 'G'
            for p in players:
                pos = p.get("position", {})
                if pos and pos.get("abbreviation") in ("G", "GK") or pos.get("name", "").lower().startswith("goal"):
                    # ESPN athlete id
                    athlete = p.get("athlete") or {}
                    aid = athlete.get("id")
                    # prefer starter or with stats > 0 minutes
                    stats = p.get("statistics") or []
                    is_starter = p.get("starter") or any(s.get("name") == "Goalie" for s in stats)
                    goalie_id = int(aid) if aid is not None else None
                    if is_starter:
                        break
            if team_loc == "home":
                home_id = goalie_id
            else:
                away_id = goalie_id

        return (home_id, away_id)
    except Exception:
        return (None, None)


def extract_goalie_stats_for_game(game_pk: int) -> Dict[int, dict]:
    """Return a mapping of goalie_id -> stats dict for goalies who played in the game.

    Stats dict may include: {'saves': int, 'shots': int, 'sv_pct': float, 'name': str}
    """
    out = {}
    data = fetch_boxscore(game_pk)
    if not data:
        return out
    try:
        events = data.get("events", [])
        event = events[0] if events else data
        comp = event.get("competitions", [])[0]
        box = comp.get("boxscore") or comp.get("boxscoreSummary") or {}
        teams = box.get("teams", []) if box else []
        for t in teams:
            players = t.get("players") or []
            for p in players:
                pos = p.get("position", {})
                if pos and pos.get("abbreviation") in ("G", "GK") or pos.get("name", "").lower().startswith("goal"):
                    athlete = p.get("athlete") or {}
                    aid = athlete.get("id")
                    name = athlete.get("displayName")
                    stats = p.get("statistics") or []
                    # Search for saves/shots in stat items
                    saves = None
                    shots = None
                    for s in stats:
                        # ESPN statistic entries have 'name' and 'value'
                        n = s.get("name", "").lower()
                        v = s.get("value")
                        if "save" in n and saves is None:
                            try:
                                saves = int(v)
                            except Exception:
                                pass
                        if "shot" in n and shots is None:
                            try:
                                shots = int(v)
                            except Exception:
                                pass
                    sv_pct = None
                    if shots is not None and shots >= 0 and saves is not None:
                        try:
                            sv_pct = max(0.0, min(1.0, (saves / shots)))
                        except Exception:
                            sv_pct = None
                    if aid is not None:
                        out[int(aid)] = {"saves": saves, "shots": shots, "sv_pct": sv_pct, "name": name}
    except Exception:
        pass
    return out


def get_goalie_rolling_stats(goalie_id: int, before_date: datetime, window: int = 5) -> dict:
    """Compute rolling sv_pct for goalie using recent games before before_date.

    This scans recent days starting from before_date - 60 days (configurable) and returns the mean
    sv_pct over the most recent `window` games where the goalie had stats.
    """
    if goalie_id is None:
        return {"sv_pct": None, "games": 0}

    # search up to 60 days back for games
    import pandas as pd

    start = (pd.to_datetime(before_date) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    end = (pd.to_datetime(before_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        from .data import fetch_schedule
    except Exception:
        return {"sv_pct": None, "games": 0}

    sched = fetch_schedule(start, end)
    if sched.empty:
        return {"sv_pct": None, "games": 0}
    sched = sched.sort_values("game_date", ascending=False)
    seen = []
    for _, row in sched.iterrows():
        pk = row["game_pk"]
        gstats = extract_goalie_stats_for_game(pk)
        if goalie_id in gstats:
            gs = gstats[goalie_id]
            if gs.get("sv_pct") is not None:
                seen.append(gs.get("sv_pct"))
        if len(seen) >= window:
            break

    if not seen:
        return {"sv_pct": None, "games": 0}
    return {"sv_pct": float(sum(seen) / len(seen)), "games": len(seen)}
