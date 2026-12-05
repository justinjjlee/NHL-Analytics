"""DraftKings prices through ESPN's public APIs (no key): game lines and player props.

Why: the NHL partner feed (market.fetch_live_market) only switches to the next slate around 7 pm ET the
evening before, and often lists only part of it, so a morning run, or any afternoon game, found no prices.
ESPN republishes the same DraftKings book for every game on the day, plus player props.

Game lines come back in the NHL feed's long format and go through market.wide(), so the columns match
fetch_live_market exactly.

Props: ESPN lists two-sided markets ("Total Shots on Goal" 2.5) as a pair of unlabelled prices. The over
is listed first (checked against the one-sided "N+" milestone prices for the same player: 538 of 546
pairs on 2026-12-05, the rest coin-flips where the check can't tell). The milestone check is still run
on every pair and swaps or drops a pair it clearly contradicts. One-sided markets (milestones, anytime
goalscorer) have no under, so their implied probability keeps the bookmaker's margin.
No blocked-shots market is offered.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from .http import get_session
from .starters import ESPN_TO_NHL

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
PROPS_URL = ("https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{eid}/competitions/{eid}"
             "/odds/{provider}/propBets?limit=1000")
ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{tid}/roster"
DRAFTKINGS = "100"

# ESPN market name -> (stat in src/props.py, kind)
PROP_MARKETS = {
    "Total Shots on Goal": ("sog", "ou"),
    "Total Points": ("points", "ou"),
    "Total Assists": ("assists", "ou"),
    "Total Saves": ("saves", "ou"),
    "Shots on Goal Milestones": ("sog", "milestone"),
    "Points Milestones": ("points", "milestone"),
    "Assists Milestones": ("assists", "milestone"),
    "Goals Milestones": ("goals", "milestone"),
    "Goalkeeper Saves Milestones": ("saves", "milestone"),
    "Anytime Goalscorer": ("goals", "anytime"),
}
SWAP_MARGIN = 0.03  # milestone check: swap a pair only when the second price is this much closer
DROP_GAP = 0.10     # ...and drop it when neither side is within this of the milestone's implied prob

BOOK_COLS = ["game_pk", "team", "espn_id", "espn_name", "stat", "line", "two_sided", "over_price",
             "under_price", "p_over_market", "over_open", "updated_utc"]


def american(v) -> float:
    """'+150' / '-120' / 'EVEN' / 150 -> float American odds (nan if unparseable)."""
    if v is None:
        return np.nan
    s = str(v).strip().upper()
    if s in ("EVEN", "EV", "PK"):
        return 100.0
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return np.nan


def implied(a) -> np.ndarray:
    """Implied probability of American odds, margin included."""
    a = np.asarray(a, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, 100 / (a + 100), -a / (-a + 100))


def _tri(abbr: str) -> str:
    return ESPN_TO_NHL.get(abbr, abbr)


def fetch_events(day: pd.Timestamp, session=None) -> list:
    """ESPN scoreboard events for an Eastern date."""
    s = session or get_session()
    r = s.get(SCOREBOARD, params={"dates": pd.Timestamp(day).strftime("%Y%m%d")}, timeout=20)
    r.raise_for_status()
    return r.json().get("events", [])


def _teams(ev: dict) -> dict:
    comp = ev["competitions"][0]
    return {c["homeAway"]: {"tri": _tri(c["team"]["abbreviation"]), "espn_team": c["team"]["id"]}
            for c in comp["competitors"]}


def match_games(events: list, slate: pd.DataFrame) -> dict:
    """ESPN event id -> NHL game_pk, by home/away tricode (one meeting per day)."""
    key = {(r.home_team, r.away_team): int(r.game_pk) for r in slate.itertuples()}
    out = {}
    for ev in events:
        t = _teams(ev)
        if "home" in t and "away" in t:
            pk = key.get((t["home"]["tri"], t["away"]["tri"]))
            if pk is not None:
                out[ev["id"]] = pk
    return out


def _pregame(ev: dict) -> bool:
    return ev["competitions"][0].get("status", {}).get("type", {}).get("state", "pre") == "pre"


def game_line_rows(events: list, games: dict, fetched_utc: str) -> pd.DataFrame:
    """DraftKings moneyline / total / puck line per pre-game event, in the NHL feed's long format
    (parsing shared with the odds puller: src/data/apinhle/odds_sources.py)."""
    from .market import apinhle

    S = apinhle("odds_sources")
    rows = [r for ev in events if ev["id"] in games
            for r in S.espn_event_rows(ev, {"gameid": games[ev["id"]]}, fetched_utc)]
    return pd.DataFrame(rows)


def fetch_espn_market(slate: pd.DataFrame, day: pd.Timestamp, session=None) -> pd.DataFrame:
    """Same columns as market.fetch_live_market, for the slate's games that have not started."""
    from .market import wide

    events = fetch_events(day, session)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    long = game_line_rows(events, match_games(events, slate), now)
    if long.empty:
        return pd.DataFrame(columns=["game_pk"])
    return wide(long).assign(odds_source="ESPN (DraftKings)")


# ── player props ─────────────────────────────────────────────────────────────────────────────────

def _athlete_id(item: dict) -> Optional[str]:
    ref = (item.get("athlete") or {}).get("$ref", "")
    return ref.split("/athletes/")[1].split("?")[0] if "/athletes/" in ref else None


def parse_prop_items(items: list) -> pd.DataFrame:
    """ESPN propBets items -> one row per (athlete, stat, line, kind) with over/under prices."""
    raw = []
    for order, i in enumerate(items):
        name = (i.get("type") or {}).get("name")
        if name not in PROP_MARKETS or _athlete_id(i) is None:
            continue
        stat, kind = PROP_MARKETS[name]
        tgt = ((i.get("current") or {}).get("target") or {}).get("value")
        if kind == "anytime":
            line = 0.5
        elif tgt is None:
            continue
        else:
            line = float(tgt) - 0.5 if kind == "milestone" else float(tgt)  # "3+" = over 2.5
        am = (i.get("odds") or {}).get("american") or {}
        raw.append({"espn_id": _athlete_id(i), "stat": stat, "kind": kind, "line": line, "order": order,
                    "price": american(am.get("value")), "open": american(am.get("open")),
                    "updated_utc": i.get("lastUpdated")})
    r = pd.DataFrame(raw, columns=["espn_id", "stat", "kind", "line", "order", "price", "open", "updated_utc"])
    if r.empty:
        return pd.DataFrame(columns=[c for c in BOOK_COLS if c not in ("game_pk", "team", "espn_name")])
    r = r[r["price"].notna()].sort_values("order")

    one = r[r["kind"] != "ou"].drop_duplicates(["espn_id", "stat", "line"])  # anytime == goals 1+
    ms = one.set_index(["espn_id", "stat", "line"])["price"]

    rows = []
    for (aid, stat, line), g in r[r["kind"] == "ou"].groupby(["espn_id", "stat", "line"], sort=False):
        if len(g) != 2:
            continue
        o, u = g.iloc[0], g.iloc[1]
        m = ms.get((aid, stat, line))
        if m is not None and np.isfinite(m):
            pm, po, pu = float(implied(m)), float(implied(o["price"])), float(implied(u["price"]))
            if min(abs(po - pm), abs(pu - pm)) > DROP_GAP:
                continue
            if abs(pu - pm) + SWAP_MARGIN < abs(po - pm):
                o, u = u, o
        rows.append({"espn_id": aid, "stat": stat, "line": line, "two_sided": True, "over_price": o["price"],
                     "under_price": u["price"], "over_open": o["open"], "updated_utc": o["updated_utc"]})
    two = pd.DataFrame(rows)
    have = set(zip(two["espn_id"], two["stat"], two["line"])) if len(two) else set()
    one = one[[k not in have for k in zip(one["espn_id"], one["stat"], one["line"])]]
    one = pd.DataFrame({"espn_id": one["espn_id"], "stat": one["stat"], "line": one["line"], "two_sided": False,
                        "over_price": one["price"], "under_price": np.nan, "over_open": one["open"],
                        "updated_utc": one["updated_utc"]})
    book = pd.concat([x for x in (two, one) if len(x)], ignore_index=True)
    if book.empty:
        return pd.DataFrame(columns=[c for c in BOOK_COLS if c not in ("game_pk", "team", "espn_name")])
    po, pu = implied(book["over_price"]), implied(book["under_price"].fillna(0))
    # two-sided: proportional de-vig; one-sided: implied probability, margin included (an upper bound)
    book["p_over_market"] = np.where(book["two_sided"], po / (po + pu), po)
    return book


def fetch_roster(espn_team: str, session=None) -> pd.DataFrame:
    s = session or get_session()
    r = s.get(ROSTER_URL.format(tid=espn_team), timeout=20)
    r.raise_for_status()
    rows = [{"espn_id": str(a["id"]), "espn_name": a.get("fullName") or a.get("displayName")}
            for grp in r.json().get("athletes", []) for a in grp.get("items", [])]
    return pd.DataFrame(rows, columns=["espn_id", "espn_name"])


def fetch_espn_props(slate: pd.DataFrame, day: pd.Timestamp, session=None) -> pd.DataFrame:
    """DraftKings player-prop prices for the slate's games that have not started (BOOK_COLS)."""
    s = session or get_session()
    events = fetch_events(day, s)
    games = match_games(events, slate)
    out = []
    for ev in events:
        pk = games.get(ev["id"])
        if pk is None or not _pregame(ev):
            continue
        r = s.get(PROPS_URL.format(eid=ev["id"], provider=DRAFTKINGS), timeout=30)
        if r.status_code != 200:
            continue
        book = parse_prop_items(r.json().get("items", []))
        if book.empty:
            continue
        rosters = pd.concat([fetch_roster(t["espn_team"], s).assign(team=t["tri"]) for t in _teams(ev).values()])
        book = book.merge(rosters.drop_duplicates("espn_id"), on="espn_id", how="inner")
        out.append(book.assign(game_pk=pk))
    if not out:
        return pd.DataFrame(columns=BOOK_COLS)
    return pd.concat(out, ignore_index=True)[BOOK_COLS]
