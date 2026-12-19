"""OddsPapi parsing and storage (src/data/apinhle/oddspapi.py), offline with synthetic responses."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.market import apinhle

O = apinhle("oddspapi")
TEAM_ID = {tri: int(pid) for pid, tri in O.TEAMS.items()}
GAME = {"gameid": 2026020500, "gameType": 2, "start": "2026-12-10T00:00:00Z", "home": "BOS", "away": "DET",
        "home_id": 6, "away_id": 17}
TOTALS = {str(m): v for m, v in O.MARKETS.items() if v["kind"] == "TOTAL"}
SPREADS = {str(m): v for m, v in O.MARKETS.items() if v["kind"] == "SPREAD"}
SOG = next(m for m, v in O.MARKETS.items() if v["kind"] == "PROP:sog" and v["line"] == 2.5)


def side(mid, name):
    return next(o for o, n in O.MARKETS[mid]["outcomes"].items() if n == name)


def mid_for(table, line):
    return next(m for m, v in table.items() if v["line"] == line)


def snap(t, price, active=True):
    return {"createdAt": t, "price": price, "active": active}


def test_american():
    assert O.american(2.5) == 150 and O.american(1.5) == -200 and O.american(2.0) == 100
    assert O.american(None) != O.american(None)  # nan


def test_match_fixture_and_swapped_sides():
    fx = {"participant1Id": TEAM_ID["DET"], "participant2Id": TEAM_ID["BOS"], "startTime": "2026-12-10T00:00:00.000Z"}
    g, swapped = O.match_fixture(fx, [GAME])
    assert g["gameid"] == GAME["gameid"] and swapped
    assert O.match_fixture(dict(fx, startTime="2026-12-12T00:00:00Z"), [GAME])[0] is None
    sp = mid_for(SPREADS, -1.5)                 # participant1 (DET, away) -1.5
    prices = {("151", side("151", "1"), "0"): {"close": (2.4, "2026-12-09T23:00:00Z")},   # DET
              ("151", side("151", "2"), "0"): {"close": (1.6, "2026-12-09T23:00:00Z")},   # BOS
              (sp, side(sp, "1"), "0"): {"close": (3.0, "2026-12-09T22:00:00Z")},
              (sp, side(sp, "2"), "0"): {"close": (1.4, "2026-12-09T22:00:00Z")}}
    rows = {r["odds_description"]: r for r in O.game_rows(GAME, True, "draftkings", prices)}
    ml, pl = rows["MONEY_LINE_2_WAY"], rows["PUCK_LINE"]
    assert ml["home_odds_value"] == -167 and ml["away_odds_value"] == 140 and ml["homeTeam.abbrev"] == "BOS"
    assert pl["line"] == 1.5 and pl["home_odds_qualifier"] == "+1.5" and pl["home_odds_value"] == -250
    assert ml["bettingPartner"] == "DraftKings" and ml["source"] == "oddspapi"


def test_hist_prices_are_pre_game_and_main_total_is_nearest_even():
    start = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    t55, t65 = mid_for(TOTALS, 5.5), mid_for(TOTALS, 6.5)
    mk = {t55: {"outcomes": {side(t55, "Over"): {"players": {"0": [snap("2026-12-09T10:00:00Z", 1.5)]}},
                             side(t55, "Under"): {"players": {"0": [snap("2026-12-09T10:00:00Z", 2.6)]}}}},
          t65: {"outcomes": {side(t65, "Over"): {"players": {"0": [
                    snap("2026-12-09T10:00:00Z", 1.95), snap("2026-12-09T23:50:00Z", 2.05),
                    snap("2026-12-10T00:20:00Z", 3.5)]}},                          # in-game: ignored
                             side(t65, "Under"): {"players": {"0": [
                    snap("2026-12-09T10:00:00Z", 1.87), snap("2026-12-09T23:55:00Z", 1.80, active=False)]}}}}}
    pr = O.hist_prices(mk, start)
    over = pr[(t65, side(t65, "Over"), "0")]
    assert over["open"][0] == 1.95 and over["close"] == (2.05, "2026-12-09T23:50:00Z")
    assert pr[(t65, side(t65, "Under"), "0")]["close"][0] == 1.87       # inactive snapshot skipped
    ou = next(r for r in O.game_rows(GAME, False, "pinnacle", pr) if r["odds_description"] == "OVER_UNDER")
    assert ou["line"] == 6.5 and ou["home_odds_value"] == 105 and ou["bettingPartner"] == "Pinnacle"


def test_prop_rows_and_merge_keeps_open_and_latest_pregame_close(tmp_path):
    live = {(SOG, side(SOG, "Over"), "77"): {"open": None, "close": (2.2, "2026-12-09T15:00:00Z")},
            (SOG, side(SOG, "Under"), "77"): {"open": None, "close": (1.7, "2026-12-09T15:00:00Z")}}
    hist = {(SOG, side(SOG, "Over"), "77"): {"open": (2.0, "2026-12-08T09:00:00Z"), "close": (2.5, "2026-12-09T23:58:00Z")},
            (SOG, side(SOG, "Under"), "77"): {"open": (1.8, "2026-12-08T09:00:00Z"), "close": (1.55, "2026-12-09T23:58:00Z")}}
    a = O.prop_rows(GAME, "draftkings", live, {"77": "Zacha, Pavel"})
    b = O.prop_rows(GAME, "draftkings", hist, {})
    assert a[0]["player_name"] == "Pavel Zacha" and a[0]["stat"] == "sog" and a[0]["line"] == 2.5
    path = tmp_path / "2026_prop_odds.csv"
    O.merge_props(path, a)
    out = O.merge_props(path, b).iloc[0]
    assert len(O.merge_props(path, [])) == 1
    assert out["over_close"] == 150 and out["under_close"] == -182        # later pre-game close wins
    assert out["over_open"] == 100 and out["open_utc"] == "2026-12-08T09:00:00Z"
    assert out["player_name"] == "Pavel Zacha"                            # name carried from the live row


def test_merge_odds_prefers_latest_pregame(tmp_path):
    base = dict(gameType=2, gameid=1, **{"homeTeam.id": 1, "homeTeam.abbrev": "BOS", "awayTeam.id": 2,
                "awayTeam.abbrev": "DET"}, odds_description="MONEY_LINE_2_WAY", bettingPartner="DraftKings",
                startTimeUTC="2026-12-10T00:00:00Z", home_odds_qualifier=None, away_odds_qualifier=None, line=None)
    rows = [dict(base, home_odds_value=-150, away_odds_value=130, lastUpdatedUTC="2026-12-09T20:00:00Z", source="nhl"),
            dict(base, home_odds_value=-160, away_odds_value=140, lastUpdatedUTC="2026-12-09T23:59:00Z", source="oddspapi"),
            dict(base, home_odds_value=-900, away_odds_value=600, lastUpdatedUTC="2026-12-10T01:00:00Z", source="nhl")]
    df = O.merge_odds(tmp_path / "x.csv", rows)
    assert len(df) == 1 and df.iloc[0]["home_odds_value"] == -160
