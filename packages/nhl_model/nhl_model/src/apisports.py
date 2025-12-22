"""Helper wrapper to call api-sports.io endpoints when configured via environment variables.

This module does not assume a particular URL structure for api-sports; instead it reads
the following environment variables if present:

- APISPORTS_KEY: API key to present to the host (set as header 'x-apisports-key')
- APISPORTS_SCHEDULE_URL: full URL to call for schedules (optional)
- APISPORTS_BOXSCORE_URL: full URL to call for boxscore/summary (optional)

If the URLs are not set, higher-level code should fall back to ESPN or other data sources.
"""
import os
import logging
from typing import Optional
from .http import get_session


APISPORTS_KEY = os.environ.get("APISPORTS_KEY")
APISPORTS_SCHEDULE_URL = os.environ.get("APISPORTS_SCHEDULE_URL")
APISPORTS_BOXSCORE_URL = os.environ.get("APISPORTS_BOXSCORE_URL")


def _make_headers():
    headers = {}
    if APISPORTS_KEY:
        # api-sports usually expects a header with an API key; be conservative and set two common names
        headers["x-apisports-key"] = APISPORTS_KEY
        headers["Authorization"] = f"Bearer {APISPORTS_KEY}"
    return headers


def fetch_schedule_from_api_sports(params: dict) -> Optional[dict]:
    """Call configured schedule URL and return parsed JSON or None on failure."""
    if not APISPORTS_SCHEDULE_URL:
        return None
    try:
        session = get_session()
        session.headers.update(_make_headers())
        resp = session.get(APISPORTS_SCHEDULE_URL, params=params, timeout=20)
        if resp.status_code == 401:
            logging.error("api-sports schedule returned 401 Unauthorized. Check APISPORTS_KEY and permissions.")
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logging.exception("Error calling api-sports schedule endpoint: %s", e)
        return None


def fetch_boxscore_from_api_sports(params: dict) -> Optional[dict]:
    """Call configured boxscore URL and return parsed JSON or None on failure."""
    if not APISPORTS_BOXSCORE_URL:
        return None
    try:
        session = get_session()
        session.headers.update(_make_headers())
        resp = session.get(APISPORTS_BOXSCORE_URL, params=params, timeout=20)
        if resp.status_code == 401:
            logging.error("api-sports boxscore returned 401 Unauthorized. Check APISPORTS_KEY and permissions.")
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logging.exception("Error calling api-sports boxscore endpoint: %s", e)
        return None
