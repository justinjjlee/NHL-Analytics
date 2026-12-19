"""Extra odds sources for the stored odds files and the live run (src/data/apinhle/odds_sources.py)."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.market import apinhle, wide

S = apinhle("odds_sources")
NOW = datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc)


def team(abbrev, tid, place, common):
    return {"abbrev": abbrev, "id": tid, "placeName": {"default": place}, "commonName": {"default": common}}


SCHED = S.schedule_from_json({"gameWeek": [{"date": "2026-12-05", "games": [
    {"id": 2026020465, "gameType": 2, "startTimeUTC": "2026-12-05T18:00:00Z",
     "homeTeam": team("MTL", 8, "Montréal", "Canadiens"), "awayTeam": team("FLA", 13, "Florida", "Panthers")},
    {"id": 2026020480, "gameType": 2, "startTimeUTC": "2026-12-06T01:00:00Z",
     "homeTeam": team("STL", 19, "St. Louis", "Blues"), "awayTeam": team("UTA", 68, "Utah", "Mammoth")},
]}]})


def outcome(name, price, point=None):
    return {"name": name, "price": price, **({"point": point} if point is not None else {})}


def odds_api_event(home, away, start, books):
    return {"home_team": home, "away_team": away, "commence_time": start, "bookmakers": books}


def test_name_matching_handles_accents_and_punctuation():
    assert S.match_names(SCHED, "Montreal Canadiens", "Florida Panthers", "2026-12-05T18:00:00Z")["gameid"] == 2026020465
    assert S.match_names(SCHED, "St Louis Blues", "Utah Mammoth", "2026-12-06T01:00:00Z")["gameid"] == 2026020480
    assert S.match_names(SCHED, "Florida Panthers", "Montreal Canadiens", "2026-12-05T18:00:00Z") is None  # home/away
    assert S.match_names(SCHED, "Montreal Canadiens", "Florida Panthers", "2026-12-09T18:00:00Z") is None  # other day
    assert S.match_tricodes(SCHED, "STL", "UTA", "2026-12-06T01:00Z")["gameid"] == 2026020480


def test_odds_api_rows_per_book_and_market():
    lu = "2026-12-05T15:30:00Z"
    ev = odds_api_event("Montréal Canadiens", "Florida Panthers", "2026-12-05T18:00:00Z", [
        {"key": "draftkings", "markets": [
            {"key": "h2h", "last_update": lu, "outcomes": [outcome("Montréal Canadiens", -118),
                                                           outcome("Florida Panthers", -102)]},
            {"key": "totals", "last_update": lu, "outcomes": [outcome("Over", -125, 5.5), outcome("Under", 105, 5.5)]},
            {"key": "spreads", "last_update": lu, "outcomes": [outcome("Montréal Canadiens", 215, -1.5),
                                                               outcome("Florida Panthers", -265, 1.5)]}]},
        {"key": "fanduel", "markets": [
            {"key": "h2h", "last_update": lu, "outcomes": [outcome("Montréal Canadiens", -120),
                                                           outcome("Florida Panthers", 100)]}]},
        {"key": "betmgm", "markets": [{"key": "h2h", "outcomes": []}]},
    ])
    started = odds_api_event("St. Louis Blues", "Utah Mammoth", "2026-12-05T15:00:00Z", ev["bookmakers"])
    out = S.odds_api_rows_from_json([ev, started], SCHED, now=NOW)
    assert set(out) == {"US", "CA"}
    us = pd.DataFrame(out["US"]).set_index("odds_description")
    assert set(us["gameid"]) == {2026020465} and (us["bettingPartner"] == "DraftKings").all()
    assert us.loc["MONEY_LINE_2_WAY", "home_odds_value"] == -118
    assert us.loc["OVER_UNDER", "line"] == 5.5 and us.loc["OVER_UNDER", "home_odds_qualifier"] == "O5.5"
    assert us.loc["PUCK_LINE", "line"] == -1.5 and us.loc["PUCK_LINE", "away_odds_qualifier"] == "+1.5"
    assert (us["lastUpdatedUTC"] == lu).all() and (us["source"] == "the-odds-api").all()
    ca = pd.DataFrame(out["CA"])
    assert len(ca) == 1 and ca["bettingPartner"].iloc[0] == "FanDuel"
    assert list(pd.DataFrame(out["US"]).columns) == S.SOURCE_COLUMNS
    w = wide(pd.DataFrame(out["US"])).iloc[0]   # the model's market reader takes these rows as they are
    assert w["game_pk"] == 2026020465 and w["ou_line"] == 5.5 and w["puck_line_home"] == -1.5


def test_no_key_means_no_call(monkeypatch):
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    assert S.fetch_odds_api(SCHED, session=object()) == ({}, None)


def test_espn_rows_and_newest_pregame_row_wins():
    ev = {"id": "1", "date": "2026-12-05T18:00Z", "competitions": [{
        "status": {"type": {"state": "pre"}},
        "competitors": [{"homeAway": "home", "team": {"abbreviation": "MON"}},
                        {"homeAway": "away", "team": {"abbreviation": "FLA"}}],
        "odds": [{"provider": {"id": "100"},
                  "moneyline": {"home": {"close": {"odds": "-118"}}, "away": {"close": {"odds": "-102"}}},
                  "total": {"over": {"close": {"line": "o5.5", "odds": "-125"}},
                            "under": {"close": {"line": "u5.5", "odds": "+105"}}}}]}]}
    game = S.match_tricodes(SCHED, *S.espn_tricodes(ev), ev["date"])
    rows = S.espn_event_rows(ev, game, "2026-12-05T16:00:00Z")
    assert {r["odds_description"] for r in rows} == {"MONEY_LINE_2_WAY", "OVER_UNDER"}
    assert all(r["gameid"] == 2026020465 and r["source"] == "espn" for r in rows)
    # an older NHL-feed row for the same game/market listed after it: the newer ESPN price must win
    old = dict(rows[0], lastUpdatedUTC="2026-12-04T23:30:00Z", home_odds_value=-150, away_odds_value=130)
    w = wide(pd.DataFrame(rows + [old])).iloc[0]
    assert w["home_odds_value"] == -118
