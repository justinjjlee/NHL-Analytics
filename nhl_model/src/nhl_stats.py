"""Helpers for calling the NHL Stats API (api.nhle.com/stats/rest).

This API uses a REST-style base and often expects language prefix (e.g. /en/).
We implement conservative wrappers that return JSON dict or None on errors so callers
can fall back to other sources.
"""
import logging
import os
from .http import get_session

BASE = os.environ.get("NHL_STATS_BASE", "https://api.nhle.com/stats/rest")
LANG = os.environ.get("NHL_STATS_LANG", "en")


def _build_url(path: str) -> str:
    return f"{BASE}/{LANG}{path}"


def fetch_game_nhl_stats(game_id: int) -> dict:
    """Attempt to fetch a game object from the NHL Stats API.

    This is permissive: the Stats API sometimes expects `cayenneExp` filters or
    direct query params; we'll try a few common parameter patterns.
    Returns JSON dict or None on 401/404/errors.
    """
    try:
        session = get_session()

        # Try direct game endpoint with possible query variations
        candidates = [
            ("/game", {"gameId": game_id}),
            ("/game", {"gamePk": game_id}),
            ("/game", {"cayenneExp": f"gameId={game_id}"}),
        ]
        for path, params in candidates:
            url = _build_url(path)
            try:
                r = session.get(url, params=params, timeout=20)
            except Exception as e:
                logging.debug("Error contacting NHL Stats API %s: %s", url, e)
                r = None
            if r is None:
                continue
            if r.status_code == 401:
                logging.error("401 Unauthorized when calling NHL Stats API for game %s", game_id)
                return None
            if r.status_code == 404:
                logging.debug("NHL Stats API game not found for %s (404) %s", game_id, url)
                continue
            try:
                r.raise_for_status()
                return r.json()
            except Exception:
                logging.exception("Error parsing response from NHL Stats API %s", url)
                continue
        return None
    except Exception as e:
        logging.exception("Error fetching game from NHL Stats API: %s", e)
        return None


def fetch_schedule_nhl_stats(start_date: str, end_date: str) -> dict:
    """Attempt to fetch schedule data. The Stats API tends to use `cayenneExp`,
    so we try a query that selects by date range.

    Returns JSON dict or None.
    """
    try:
        session = get_session()
        params = {"cayenneExp": f"gameDate>='{start_date}' and gameDate<='{end_date}'"}
        url = _build_url("/game")
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 401:
            logging.error("401 Unauthorized when calling NHL Stats API schedule")
            return None
        if r.status_code == 404:
            logging.debug("NHL Stats schedule endpoint returned 404 for %s-%s", start_date, end_date)
            return None
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logging.exception("Error fetching schedule from NHL Stats API: %s", e)
        return None
