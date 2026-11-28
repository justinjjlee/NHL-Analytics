"""Probable / confirmed starting goalies for a slate.

The NHL API does not publish starters before a game (the pre-game boxscore has no players and
`landing` only lists each team's goalies). ESPN's public scoreboard does: every competitor carries
`probables: [{name: "probableStartingGoalie", athlete: {displayName}, status: {name: Confirmed|Expected}}]`.

This module fetches those, maps ESPN names to NHL playerIds (team goalies from NHLe `landing` first,
then any goalie seen in latest/box player files), and returns overrides for
game_stats.add_shot_goalie_features(starters=...).

Status meaning: "Confirmed" = team/beat-reporter confirmed; "Expected" = projected by ESPN.
Lineups are usually confirmed ~1-3h before puck drop, so run predictions as late as practical.

Daily Faceoff (dailyfaceoff.com/starting-goalies) is the first source when reachable: it confirms
earlier, has three levels (Confirmed / Likely / Unconfirmed) with a timestamp and a named source per
goalie, and catches late changes ESPN misses. The data is read from the page's embedded __NEXT_DATA__
JSON (no API; robots.txt disallows /api/). Fetch it sparingly (scripts/goalie_watch.py: every 30 min).
combine_probables() merges both: the higher status wins, ties go to Daily Faceoff, and a different
name between the two sources is flagged as a conflict.
"""
import json
import logging
import re
import unicodedata
from typing import Dict, Optional, Tuple

import pandas as pd

from .http import get_session

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
NHLE_LANDING = "https://api-web.nhle.com/v1/gamecenter/{gid}/landing"
DFO_URL = "https://www.dailyfaceoff.com/starting-goalies/{day}"
STATUS_RANK = {"Confirmed": 3, "Likely": 2, "Expected": 1, "Unconfirmed": 0}
PROBABLE_COLS = ["home_team", "away_team", "side", "goalie_name", "status", "provider", "updated", "source",
                 "conflict", "other_name"]
DFO_TO_NHL = {"UTAH": "UTA", "LA": "LAK", "NJ": "NJD", "TB": "TBL", "SJ": "SJS"}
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


def parse_dfo(html: str) -> pd.DataFrame:
    """Daily Faceoff starting-goalies page -> one row per (game, side). A goalie with no news strength is
    the site's own guess and is labelled Unconfirmed."""
    m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html or "", re.S)
    if not m:
        raise ValueError("Daily Faceoff page has no __NEXT_DATA__ block (layout changed?)")
    games = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("data") or []
    rows = []
    for g in games:
        tri = {s: DFO_TO_NHL.get(g.get(f"{s}TeamAbbreviation"), g.get(f"{s}TeamAbbreviation")) for s in ("home", "away")}
        for side in ("home", "away"):
            name = g.get(f"{side}GoalieName")
            if not name:
                continue
            rows.append({"home_team": tri["home"], "away_team": tri["away"], "side": side, "goalie_name": name,
                         "status": g.get(f"{side}NewsStrengthName") or "Unconfirmed", "provider": "DailyFaceoff",
                         "updated": g.get(f"{side}NewsCreatedAt"), "source": g.get(f"{side}NewsSourceName"),
                         "game_start": g.get("dateGmt")})
    return pd.DataFrame(rows, columns=["home_team", "away_team", "side", "goalie_name", "status", "provider",
                                       "updated", "source", "game_start"])


def fetch_dfo_probables(day: pd.Timestamp, session=None) -> pd.DataFrame:
    session = session or get_session(retries=1)
    r = session.get(DFO_URL.format(day=pd.Timestamp(day).strftime("%Y-%m-%d")), timeout=30,
                    headers={"Accept": "text/html,application/xhtml+xml", "Referer": "https://www.dailyfaceoff.com/",
                             "Accept-Encoding": "gzip, deflate"})  # brotli isn't always installed
    r.raise_for_status()
    return parse_dfo(r.text)


def combine_probables(dfo: Optional[pd.DataFrame], espn: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Best guess per (game, side) from both sources. Higher status wins; ties go to Daily Faceoff.
    conflict=True when both sources name a goalie and the names differ (other_name = the loser's pick)."""
    frames = []
    for f, prov in ((dfo, "DailyFaceoff"), (espn, "ESPN")):
        if f is not None and len(f):
            f = f.copy()
            f["provider"] = f.get("provider", prov)
            f["provider"] = f["provider"].fillna(prov)
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=PROBABLE_COLS)
    a = pd.concat(frames, ignore_index=True)
    for c in PROBABLE_COLS:
        if c not in a:
            a[c] = None
    a["rank"] = a["status"].map(STATUS_RANK).fillna(0)
    a["tie"] = (a["provider"] != "DailyFaceoff").astype(int)
    out = []
    for _, g in a.groupby(["home_team", "away_team", "side"], sort=False):
        g = g.sort_values(["rank", "tie"], ascending=[False, True])
        best = g.iloc[0].copy()
        keys = {name_key(n) for n in g["goalie_name"] if name_key(n)}
        best["conflict"] = len(keys) > 1
        best["other_name"] = next((n for n in g["goalie_name"].iloc[1:] if name_key(n) != name_key(best["goalie_name"])),
                                  None)
        out.append(best)
    return pd.DataFrame(out)[PROBABLE_COLS].reset_index(drop=True)


def fetch_probables(day: pd.Timestamp, session=None) -> pd.DataFrame:
    """Daily Faceoff + ESPN, combined. Either source may fail; both failing raises."""
    got, errors = {}, []
    for prov, fn in (("dfo", fetch_dfo_probables), ("espn", fetch_espn_probables)):
        try:
            got[prov] = fn(day, session=session)
        except Exception as exc:
            errors.append(f"{prov}: {exc}")
            logging.warning("%s probable goalies unavailable: %s", prov, exc)
    if not got:
        raise RuntimeError("; ".join(errors))
    return combine_probables(got.get("dfo"), got.get("espn"))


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
                         "status": p.status, "goalie_id": pid, "provider": getattr(p, "provider", "ESPN"),
                         "updated": getattr(p, "updated", None), "conflict": bool(getattr(p, "conflict", False)),
                         "other_name": getattr(p, "other_name", None)})
        if ids["home"] or ids["away"]:
            starters[int(g.game_pk)] = (ids["home"], ids["away"])
    return starters, pd.DataFrame(info, columns=["game_pk", "side", "goalie_name", "status", "goalie_id", "provider",
                                                 "updated", "conflict", "other_name"])
