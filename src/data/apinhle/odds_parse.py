"""Flatten one game from api-web.nhle.com/v1/partner-game/{country}/now into one row per market.

Shared by data_pull_box_odds.py (live pulls) and repair_odds.py (rebuilding old CSVs from raw JSON).

Earlier CSVs lost information:
  * the `qualifier` was dropped, so the O/U line (O6.5) and the puck-line side (-1.5 / +1.5) were lost;
  * MONEY_LINE_3_WAY has two records per team (team price and "Draw"). Merging home and away on the
    description alone paired them arbitrarily, so many rows held the draw price instead of the team price.

Columns added: home_odds_qualifier, away_odds_qualifier, line
  line = total goals for OVER_UNDER, the HOME handicap for PUCK_LINE (-1.5 = home gives 1.5), else NaN.
The draw price is its own market, MONEY_LINE_3_WAY_DRAW (same price on both sides).
"""
import math

DRAW = "MONEY_LINE_3_WAY_DRAW"
COLUMNS = [
    "gameType", "gameid", "homeTeam.id", "homeTeam.abbrev", "awayTeam.id", "awayTeam.abbrev",
    "odds_description", "home_odds_value", "away_odds_value", "bettingPartner", "startTimeUTC",
    "lastUpdatedUTC", "home_odds_qualifier", "away_odds_qualifier", "line",
]


def _side(odds):
    out = {}
    for o in odds or []:
        desc, q = o.get("description"), o.get("qualifier") or ""
        if desc == "MONEY_LINE_3_WAY" and q.lower() == "draw":
            desc = DRAW
        out.setdefault(desc, (o.get("value"), q))
    return out


def _num(s):
    try:
        return float(str(s).lstrip("OUou"))
    except (TypeError, ValueError):
        return math.nan


def market_line(desc, home_q, away_q):
    if desc == "OVER_UNDER":
        return _num(home_q or away_q)
    if desc == "PUCK_LINE":
        h = _num(home_q)
        return h if not math.isnan(h) else -_num(away_q)
    return math.nan


def game_rows(game, last_updated=None, partner=None):
    """Rows for one game dict. last_updated/partner default to values stored on the game itself."""
    home, away = game.get("homeTeam", {}), game.get("awayTeam", {})
    hs, as_ = _side(home.get("odds")), _side(away.get("odds"))
    rows = []
    for desc in hs.keys() & as_.keys():
        (hv, hq), (av, aq) = hs[desc], as_[desc]
        rows.append({
            "gameType": game.get("gameType"), "gameid": game.get("gameId"),
            "homeTeam.id": home.get("id"), "homeTeam.abbrev": home.get("abbrev"),
            "awayTeam.id": away.get("id"), "awayTeam.abbrev": away.get("abbrev"),
            "odds_description": desc, "home_odds_value": hv, "away_odds_value": av,
            "bettingPartner": partner or game.get("bettingPartner"),
            "startTimeUTC": game.get("startTimeUTC"),
            "lastUpdatedUTC": last_updated or game.get("lastUpdatedUTC"),
            "home_odds_qualifier": hq, "away_odds_qualifier": aq, "line": market_line(desc, hq, aq),
        })
    return rows
