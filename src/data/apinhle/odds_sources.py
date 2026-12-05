"""Pre-game odds from sources other than the NHL partner feed, in odds_parse.COLUMNS format.

Why: the NHL feed (partner-game/{country}/now) only switches to the next slate around 7 pm ET the
evening before, and often lists only part of it, so afternoon games and part of most slates never got a
stored pre-game line. These sources fill the gaps:

  * ESPN scoreboard (no key): DraftKings moneyline, total and puck line for every game of the day -> US.
  * The Odds API (https://the-odds-api.com, key in THE_ODDS_API_KEY): DraftKings -> US and FanDuel -> CA
    (the CA partner feed is FanDuel). Skipped when no key is set. Cost per call = markets x regions, so
    the default h2h,totals is 2 credits; at the workflow's 7 pulls a day that is ~430 a month, inside the
    free tier's 500. Set ODDS_API_MARKETS=h2h,totals,spreads to add the puck line (3 credits a call).

Rows use the same partner names as the NHL feed ("DraftKings", "FanDuel"), so the puller's dedupe on
(gameid, odds_description, bettingPartner) keeps the latest pre-game price whichever source it came
from, and every consumer keeps working unchanged. `source` records where each row came from.

Games are matched to NHL game ids through the NHL schedule: by tricode (ESPN) or full team name (The Odds
API), for a game starting within 18 hours of the source's start time.
"""
from __future__ import annotations

import math
import os
import unicodedata
from datetime import datetime, timedelta, timezone

import requests

from odds_parse import COLUMNS, market_line

NHL_SCHEDULE = "https://api-web.nhle.com/v1/schedule/{day}"
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
ODDS_API = "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds"
ESPN_TO_NHL = {"NJ": "NJD", "TB": "TBL", "SJ": "SJS", "LA": "LAK", "UTAH": "UTA", "WAS": "WSH", "MON": "MTL"}
ODDS_API_BOOKS = {"draftkings": ("DraftKings", "US"), "fanduel": ("FanDuel", "CA")}
SOURCE_COLUMNS = COLUMNS + ["source"]
MATCH_HOURS = 18


def utc_stamp(t: datetime | None = None) -> str:
    return (t or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _time(s) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def american(v) -> float:
    s = str(v).strip().upper() if v is not None else ""
    if s in ("EVEN", "EV", "PK"):
        return 100.0
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return math.nan


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


# ── NHL schedule ────────────────────────────────────────────────────────────────────────────────

def schedule_from_json(data: dict) -> list:
    games = []
    for day in data.get("gameWeek", []):
        for g in day.get("games", []):
            h, a = g.get("homeTeam", {}), g.get("awayTeam", {})
            name = lambda t: f"{(t.get('placeName') or {}).get('default', '')} {(t.get('commonName') or {}).get('default', '')}"
            games.append({"gameid": g.get("id"), "gameType": g.get("gameType"), "start": g.get("startTimeUTC"),
                          "home": h.get("abbrev"), "away": a.get("abbrev"), "home_id": h.get("id"),
                          "away_id": a.get("id"), "home_name": norm_name(name(h)), "away_name": norm_name(name(a)),
                          "home_common": norm_name((h.get("commonName") or {}).get("default", "")),
                          "away_common": norm_name((a.get("commonName") or {}).get("default", ""))})
    return games


def fetch_schedule(day: str, session=None) -> list:
    """NHL games for the week starting at day (YYYY-MM-DD)."""
    r = (session or requests).get(NHL_SCHEDULE.format(day=day), timeout=20)
    r.raise_for_status()
    return schedule_from_json(r.json())


def _near(game: dict, start) -> bool:
    gs, s = _time(game.get("start")), _time(start)
    return gs is None or s is None or abs(gs - s) <= timedelta(hours=MATCH_HOURS)


def match_tricodes(schedule: list, home: str, away: str, start) -> dict | None:
    return next((g for g in schedule if g["home"] == home and g["away"] == away and _near(g, start)), None)


def _team_is(full: str, name: str, common: str) -> bool:
    n = norm_name(full)
    return n == name or (bool(common) and n.endswith(common))


def match_names(schedule: list, home: str, away: str, start) -> dict | None:
    return next((g for g in schedule if _team_is(home, g["home_name"], g["home_common"])
                 and _team_is(away, g["away_name"], g["away_common"]) and _near(g, start)), None)


def row(game: dict, desc: str, hv, av, hq, aq, partner: str, start, updated: str, source: str) -> dict:
    return {"gameType": game.get("gameType"), "gameid": game.get("gameid"),
            "homeTeam.id": game.get("home_id"), "homeTeam.abbrev": game.get("home"),
            "awayTeam.id": game.get("away_id"), "awayTeam.abbrev": game.get("away"),
            "odds_description": desc, "home_odds_value": hv, "away_odds_value": av, "bettingPartner": partner,
            "startTimeUTC": utc_stamp(_time(start)) if _time(start) else start, "lastUpdatedUTC": updated,
            "home_odds_qualifier": hq, "away_odds_qualifier": aq, "line": market_line(desc, hq, aq),
            "source": source}


def _fmt_line(x: float) -> str:
    return f"{x:+g}"


# ── ESPN ────────────────────────────────────────────────────────────────────────────────────────

def espn_event_rows(ev: dict, game: dict, fetched: str) -> list:
    """DraftKings game lines from one ESPN scoreboard event (pre-game only)."""
    comp = (ev.get("competitions") or [{}])[0]
    if comp.get("status", {}).get("type", {}).get("state", "pre") != "pre":
        return []
    odds = next((o for o in comp.get("odds", []) if str(o.get("provider", {}).get("id")) == "100"), None)
    if odds is None:
        return []
    cur = lambda side: ((side or {}).get("close") or {})
    start, rows = ev.get("date"), []
    ml = odds.get("moneyline") or {}
    h, a = american(cur(ml.get("home")).get("odds")), american(cur(ml.get("away")).get("odds"))
    if not (math.isnan(h) or math.isnan(a)):
        rows.append(row(game, "MONEY_LINE_2_WAY", h, a, None, None, "DraftKings", start, fetched, "espn"))
    tot = odds.get("total") or {}
    ov, un = cur(tot.get("over")), cur(tot.get("under"))
    o, u = american(ov.get("odds")), american(un.get("odds"))
    line = american(str(ov.get("line", "")).lstrip("oOuU"))
    if not (math.isnan(o) or math.isnan(u) or math.isnan(line)):
        rows.append(row(game, "OVER_UNDER", o, u, f"O{line:g}", f"U{line:g}", "DraftKings", start, fetched, "espn"))
    ps = odds.get("pointSpread") or {}
    ph, pa = cur(ps.get("home")), cur(ps.get("away"))
    hv, av, pl = american(ph.get("odds")), american(pa.get("odds")), american(ph.get("line"))
    if not (math.isnan(hv) or math.isnan(av) or math.isnan(pl)):
        rows.append(row(game, "PUCK_LINE", hv, av, _fmt_line(pl), _fmt_line(-pl), "DraftKings", start, fetched,
                        "espn"))
    return rows


def espn_tricodes(ev: dict) -> tuple:
    t = {c["homeAway"]: ESPN_TO_NHL.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
         for c in (ev.get("competitions") or [{}])[0].get("competitors", [])}
    return t.get("home"), t.get("away")


def fetch_espn_events(day: str, session=None) -> list:
    r = (session or requests).get(ESPN_SCOREBOARD, params={"dates": day.replace("-", "")}, timeout=20)
    r.raise_for_status()
    return r.json().get("events", [])


def espn_rows(days: list, schedule: list, session=None) -> list:
    fetched, rows = utc_stamp(), []
    for day in days:
        for ev in fetch_espn_events(day, session):
            game = match_tricodes(schedule, *espn_tricodes(ev), ev.get("date"))
            if game:
                rows += espn_event_rows(ev, game, fetched)
    return rows


# ── The Odds API ────────────────────────────────────────────────────────────────────────────────

def odds_api_rows_from_json(events: list, schedule: list, books=ODDS_API_BOOKS, now: datetime | None = None) -> dict:
    """The Odds API /odds response -> {country: rows}. Games already started are skipped."""
    now = now or datetime.now(timezone.utc)
    out = {}
    for ev in events:
        start = ev.get("commence_time")
        if _time(start) is not None and _time(start) <= now:
            continue
        game = match_names(schedule, ev.get("home_team", ""), ev.get("away_team", ""), start)
        if game is None:
            continue
        home, away = ev.get("home_team"), ev.get("away_team")
        for bk in ev.get("bookmakers", []):
            if bk.get("key") not in books:
                continue
            partner, country = books[bk["key"]]
            for m in bk.get("markets", []):
                updated = utc_stamp(_time(m.get("last_update") or bk.get("last_update")) or now)
                oc = {o.get("name"): o for o in m.get("outcomes", [])}
                add = lambda *a: out.setdefault(country, []).append(
                    row(game, *a, partner, start, updated, "the-odds-api"))
                if m.get("key") == "h2h" and home in oc and away in oc:
                    add("MONEY_LINE_2_WAY", oc[home]["price"], oc[away]["price"], None, None)
                elif m.get("key") == "totals" and "Over" in oc and "Under" in oc:
                    L = oc["Over"].get("point")
                    add("OVER_UNDER", oc["Over"]["price"], oc["Under"]["price"], f"O{L:g}", f"U{L:g}")
                elif m.get("key") == "spreads" and home in oc and away in oc:
                    add("PUCK_LINE", oc[home]["price"], oc[away]["price"], _fmt_line(oc[home]["point"]),
                        _fmt_line(oc[away]["point"]))
    return out


def fetch_odds_api(schedule: list, api_key: str | None = None, markets: str | None = None,
                   books=ODDS_API_BOOKS, session=None) -> tuple:
    """({country: rows}, remaining credits or None). ({}, None) when no key is configured."""
    api_key = api_key or os.environ.get("THE_ODDS_API_KEY")
    if not api_key:
        return {}, None
    markets = markets or os.environ.get("ODDS_API_MARKETS") or "h2h,totals"  # unset repo var arrives as ""
    r = (session or requests).get(ODDS_API, timeout=30, params={
        "apiKey": api_key, "bookmakers": ",".join(books), "markets": markets, "oddsFormat": "american",
        "dateFormat": "iso"})
    r.raise_for_status()
    return odds_api_rows_from_json(r.json(), schedule, books), r.headers.get("x-requests-remaining")
