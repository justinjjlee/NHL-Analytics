"""Probable / confirmed starting goalies for a slate.

The NHL API does not publish starters before a game (the pre-game boxscore has no players and
`landing` only lists each team's goalies). ESPN's public scoreboard does: every competitor carries
`probables: [{name: "probableStartingGoalie", athlete: {displayName}, status: {name: Confirmed|Expected}}]`.

This module fetches those, maps ESPN names to NHL playerIds (team goalies from NHLe `landing` first,
then any goalie seen in latest/box player files), and returns overrides for
game_stats.add_shot_goalie_features(starters=...).

Status meaning: "Confirmed" = team/beat-reporter confirmed; "Expected" = projected by ESPN.
Lineups are usually confirmed ~1-3h before puck drop, so run predictions as late as practical.
"""
import logging
import unicodedata
from typing import Dict, Optional, Tuple

import pandas as pd

from .http import get_session

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
NHLE_LANDING = "https://api-web.nhle.com/v1/gamecenter/{gid}/landing"
ESPN_TO_NHL = {"NJ": "NJD", "TB": "TBL", "SJ": "SJS", "LA": "LAK", "UTAH": "UTA", "WAS": "WSH", "MON": "MTL"}


def name_key(name: Optional[str]) -> Optional[Tuple[str, str]]:
    """'Andrei Vasilevskiy' / 'A. Vasilevskiy' -> ('a', 'vasilevskiy'). Accents and punctuation dropped."""
    if not name or not isinstance(name, str):
        return None
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace(".", " ")
    parts = [p for p in s.replace("-", " ").split() if p]
    if len(parts) < 2:
        return None
    return parts[0][0], parts[-1]


def fetch_espn_probables(day: pd.Timestamp, session=None) -> pd.DataFrame:
    """One row per (game, side): espn date, home/away NHL tricodes, goalie name and status."""
    session = session or get_session()
    r = session.get(ESPN_SCOREBOARD, params={"dates": pd.Timestamp(day).strftime("%Y%m%d")}, timeout=30)
    r.raise_for_status()
    rows = []
    for e in r.json().get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        tri = {s: ESPN_TO_NHL.get(teams[s]["team"]["abbreviation"], teams[s]["team"]["abbreviation"]) for s in teams}
        for side in ("home", "away"):
            pr = next((p for p in teams[side].get("probables", []) if p.get("name") == "probableStartingGoalie"), None)
            if not pr:
                continue
            st = pr.get("status")
            rows.append({"home_team": tri["home"], "away_team": tri["away"], "side": side,
                         "goalie_name": (pr.get("athlete") or {}).get("displayName"),
                         "status": (st.get("name") if isinstance(st, dict) else st) or "Expected"})
    return pd.DataFrame(rows, columns=["home_team", "away_team", "side", "goalie_name", "status"])


def _landing_goalies(gid: int, session) -> Dict[str, Dict[Tuple[str, str], int]]:
    try:
        r = session.get(NHLE_LANDING.format(gid=gid), timeout=30)
        gc = r.json().get("matchup", {}).get("goalieComparison", {})
    except Exception as exc:  # landing is best-effort
        logging.warning("landing fetch failed for %s: %s", gid, exc)
        return {}
    out = {}
    for side, key in (("home", "homeTeam"), ("away", "awayTeam")):
        out[side] = {name_key((g.get("name") or {}).get("default")): g["playerId"]
                     for g in gc.get(key, {}).get("leaders", []) if g.get("playerId")}
    return out


def goalie_directory(players: pd.DataFrame) -> Dict[Tuple[str, str], int]:
    """name key -> playerId for every goalie in the box-score player files (latest appearance wins)."""
    if players is None or "name.default" not in players or players.empty:
        return {}
    g = players[players["position"] == "G"].sort_values("gameid")
    d: Dict[Tuple[str, str], int] = {}
    for n, pid in zip(g["name.default"], g["playerId"]):
        k = name_key(n)
        if k:
            d[k] = int(pid)
    return d


def resolve_starters(slate: pd.DataFrame, probables: pd.DataFrame, directory: Dict[Tuple[str, str], int],
                     session=None, use_landing: bool = True):
    """Match probables to slate games (by home/away tricode). Returns (starters, info):
    starters: game_pk -> (home_id or None, away_id or None); info: DataFrame of what was matched."""
    session = session or get_session()
    starters, info = {}, []
    for g in slate.itertuples():
        pr = probables[(probables.home_team == g.home_team) & (probables.away_team == g.away_team)]
        if pr.empty:
            continue
        land = _landing_goalies(int(g.game_pk), session) if use_landing else {}
        ids = {"home": None, "away": None}
        for p in pr.itertuples():
            k = name_key(p.goalie_name)
            pid = land.get(p.side, {}).get(k) or directory.get(k)
            if pid is None:
                logging.warning("could not map %s goalie %r for game %s", p.side, p.goalie_name, g.game_pk)
            ids[p.side] = pid
            info.append({"game_pk": g.game_pk, "side": p.side, "goalie_name": p.goalie_name,
                         "status": p.status, "goalie_id": pid})
        if ids["home"] or ids["away"]:
            starters[int(g.game_pk)] = (ids["home"], ids["away"])
    return starters, pd.DataFrame(info, columns=["game_pk", "side", "goalie_name", "status", "goalie_id"])
