"""Betting-market data from the repo's odds feed (latest/box/*_odds*.csv) and the live NHL partner feed.

One wide row per game: de-vigged moneyline, O/U line with de-vigged P(over), and puck line.
Only pre-game prices are used: the feed is scraped on a schedule and many stored rows are in-game
prices that already reflect the score.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import american_to_decimal, devig_two_way

LIVE_URL = "https://api-web.nhle.com/v1/partner-game/{country}/now"


def _pregame(o: pd.DataFrame) -> pd.DataFrame:
    if not {"lastUpdatedUTC", "startTimeUTC"} <= set(o.columns):
        return o
    upd = pd.to_datetime(o["lastUpdatedUTC"], utc=True, errors="coerce")
    start = pd.to_datetime(o["startTimeUTC"], utc=True, errors="coerce")
    o = o.assign(lead_hours=(start - upd).dt.total_seconds() / 3600)
    return o[o["lead_hours"] >= 0]


def wide(o: pd.DataFrame) -> pd.DataFrame:
    """Long odds rows (one per game x market) -> one row per game_pk."""
    o = o.rename(columns={"gameId": "game_pk", "gameid": "game_pk"})
    if o.empty:
        return pd.DataFrame(columns=["game_pk"])
    o = o.copy()
    if "lastUpdatedUTC" in o:  # several sources per game (NHL feed, ESPN, The Odds API): newest wins below
        o["_t"] = pd.to_datetime(o["lastUpdatedUTC"], utc=True, errors="coerce")
        o = o.sort_values("_t", kind="stable", na_position="first").drop(columns="_t")
    o["dec_h"] = american_to_decimal(o["home_odds_value"])
    o["dec_a"] = american_to_decimal(o["away_odds_value"])
    o["p_h"], o["overround"] = devig_two_way(o["dec_h"], o["dec_a"])
    keep = [c for c in ("lastUpdatedUTC", "startTimeUTC", "lead_hours") if c in o]

    ml = o[o["odds_description"] == "MONEY_LINE_2_WAY"].drop_duplicates("game_pk", keep="last")
    out = ml[["game_pk", "home_odds_value", "away_odds_value", "dec_h", "dec_a", "p_h", "overround"] + keep].rename(
        columns={"dec_h": "dec_home", "dec_a": "dec_away", "p_h": "p_market",
                 "lastUpdatedUTC": "odds_updated_utc"})
    if "line" in o:
        ou = o[(o["odds_description"] == "OVER_UNDER") & o["line"].notna()].drop_duplicates("game_pk", keep="last")
        # In the feed the home side of OVER_UNDER is the Over and the away side is the Under
        ou = ou[["game_pk", "line", "p_h", "home_odds_value", "away_odds_value"]].rename(
            columns={"line": "ou_line", "p_h": "p_over_market", "home_odds_value": "over_odds",
                     "away_odds_value": "under_odds"})
        pl = o[(o["odds_description"] == "PUCK_LINE") & o["line"].notna()].drop_duplicates("game_pk", keep="last")
        pl = pl[["game_pk", "line", "p_h", "home_odds_value", "away_odds_value"]].rename(
            columns={"line": "puck_line_home", "p_h": "p_puck_home_market", "home_odds_value": "puck_home_odds",
                     "away_odds_value": "puck_away_odds"})
        out = out.merge(ou, on="game_pk", how="outer").merge(pl, on="game_pk", how="outer")
    return out


def load_market(box_dir, country: str = "US", seasons=None) -> pd.DataFrame:
    """Pre-game market per game from <season>_odds_<country>.csv (plus the older <season>_odds.csv)."""
    box = Path(box_dir)
    files = sorted(box.glob(f"*_odds_{country}.csv"))
    if country == "US":
        files = sorted(box.glob("*_odds.csv")) + files  # 2024 file predates the country suffix (DraftKings)
    frames = []
    for f in files:
        if seasons is not None and int(f.name[:4]) not in seasons:
            continue
        o = pd.read_csv(f, low_memory=False).rename(columns={"gameId": "game_pk", "gameid": "game_pk"})
        frames.append(_pregame(o))
    if not frames:
        return pd.DataFrame(columns=["game_pk", "p_market"])
    return wide(pd.concat(frames, ignore_index=True)).drop_duplicates("game_pk", keep="last")


def apinhle(module: str):
    """Import a module shared with the data pullers in src/data/apinhle (odds_parse, odds_sources)."""
    import importlib
    import sys

    path = str(Path(__file__).resolve().parents[4] / "src" / "data" / "apinhle")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(module)


def fetch_live_market(country: str = "US", timeout: float = 15.0) -> pd.DataFrame:
    """Current partner-feed prices (pre-game games only), same columns as load_market."""
    import requests

    game_rows = apinhle("odds_parse").game_rows

    r = requests.get(LIVE_URL.format(country=country), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    rows = [row for g in data.get("games", [])
            for row in game_rows(g, last_updated=data.get("lastUpdatedUTC"),
                                 partner=(data.get("bettingPartner") or {}).get("name"))]
    return wide(_pregame(pd.DataFrame(rows)))


def fetch_odds_api_market(day, partner: str = "DraftKings") -> pd.DataFrame:
    """The Odds API prices for one book (needs THE_ODDS_API_KEY; empty without it), same columns as
    load_market. Costs credits per call, so predict_tomorrow uses it only for games no free source has."""
    S = apinhle("odds_sources")
    sched = S.fetch_schedule(str(pd.Timestamp(day).date()))
    books = {k: v for k, v in S.ODDS_API_BOOKS.items() if v[0] == partner}
    by_country, _ = S.fetch_odds_api(sched, books=books)
    rows = [r for rr in by_country.values() for r in rr]
    if not rows:
        return pd.DataFrame(columns=["game_pk"])
    return wide(_pregame(pd.DataFrame(rows))).assign(odds_source=f"The Odds API ({partner})")


def poisson_over_prob(mu, line) -> np.ndarray:
    """P(total > line) for a Poisson total with mean mu (lines are half-goals, so no push)."""
    from scipy.stats import poisson

    return poisson.sf(np.floor(np.asarray(line, float)), np.asarray(mu, float))
