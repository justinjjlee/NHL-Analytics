"""Daily Faceoff parsing, Daily Faceoff + ESPN merging, started-game freezing and the goalie watch diff."""
import json
import sys
from pathlib import Path

import pandas as pd

from src.starters import combine_probables, parse_dfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def dfo_html(games):
    blob = {"props": {"pageProps": {"date": "2026-11-28", "data": games}}}
    return f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(blob)}</script></html>'


def dfo_game(home="STL", away="WSH", hg="Jordan Binnington", ag="Clay Stevenson", hs="Confirmed", as_=None):
    return {"homeTeamAbbreviation": home, "awayTeamAbbreviation": away, "homeGoalieName": hg, "awayGoalieName": ag,
            "homeNewsStrengthName": hs, "awayNewsStrengthName": as_, "homeNewsCreatedAt": "2026-11-28T17:54:45Z",
            "awayNewsCreatedAt": None, "homeNewsSourceName": "Reporter", "awayNewsSourceName": None,
            "dateGmt": "2026-11-29T00:00:00.000Z"}


def test_parse_dfo_reads_next_data_and_labels_guesses_unconfirmed():
    d = parse_dfo(dfo_html([dfo_game(), dfo_game(home="LA", away="UTAH", hg="A Kings", ag="U Goalie")]))
    assert len(d) == 4
    home = d[(d.home_team == "STL") & (d.side == "home")].iloc[0]
    assert home.status == "Confirmed" and home.source == "Reporter" and home.provider == "DailyFaceoff"
    assert d[(d.home_team == "STL") & (d.side == "away")].iloc[0].status == "Unconfirmed"
    assert set(d.home_team) == {"STL", "LAK"} and "UTA" in set(d.away_team)


def test_parse_dfo_fails_loudly_on_a_new_layout():
    import pytest
    with pytest.raises(ValueError):
        parse_dfo("<html>no data</html>")


def test_combine_prefers_higher_status_then_dfo_and_flags_conflicts():
    dfo = parse_dfo(dfo_html([dfo_game(hs="Confirmed", as_=None)]))  # WSH away: DFO guess only
    espn = pd.DataFrame([
        {"home_team": "STL", "away_team": "WSH", "side": "home", "goalie_name": "Jordan Binnington", "status": "Expected"},
        {"home_team": "STL", "away_team": "WSH", "side": "away", "goalie_name": "Charlie Lindgren", "status": "Expected"},
        {"home_team": "DET", "away_team": "NSH", "side": "home", "goalie_name": "D Tarasov", "status": "Expected"},
    ])
    c = combine_probables(dfo, espn).set_index(["home_team", "side"])
    assert c.loc[("STL", "home"), "provider"] == "DailyFaceoff" and not c.loc[("STL", "home"), "conflict"]
    away = c.loc[("STL", "away")]  # ESPN Expected beats DFO Unconfirmed, and the names differ
    assert away.goalie_name == "Charlie Lindgren" and away.provider == "ESPN"
    assert away.conflict and away.other_name == "Clay Stevenson"
    assert c.loc[("DET", "home"), "provider"] == "ESPN"  # only ESPN has the game
    confirmed = combine_probables(parse_dfo(dfo_html([dfo_game(as_="Confirmed")])), espn).set_index(["home_team", "side"])
    assert confirmed.loc[("STL", "away"), "goalie_name"] == "Clay Stevenson"
    assert len(combine_probables(None, espn)) == 3 and combine_probables(None, None).empty


def test_freeze_started_keeps_the_pre_game_row(tmp_path):
    from predict_tomorrow import freeze_started

    now = pd.Timestamp.now(tz="UTC")
    prev = pd.DataFrame({"game_pk": [1, 2], "game_date": [now - pd.Timedelta(hours=1), now + pd.Timedelta(hours=2)],
                         "market_home": [0.55, 0.40], "already_final": [False, False]})
    prev.to_csv(tmp_path / "p.csv", index=False)
    new = prev.assign(market_home=[float("nan"), 0.42], already_final=[True, False])
    out, frozen = freeze_started(new, tmp_path / "p.csv")
    out = out.set_index("game_pk")
    assert frozen == {1}
    assert out.loc[1, "market_home"] == 0.55 and bool(out.loc[1, "already_final"])  # old line kept, final updated
    assert out.loc[2, "market_home"] == 0.42                                           # pending game refreshed
    assert freeze_started(new, tmp_path / "missing.csv")[1] == set()


def test_watch_reports_goalie_and_status_changes():
    import goalie_watch as gw

    old = gw.signature([{"home_team": "STL", "away_team": "WSH", "side": "away", "goalie_name": "Charlie Lindgren",
                         "status": "Expected"},
                        {"home_team": "STL", "away_team": "WSH", "side": "home", "goalie_name": "Jordan Binnington",
                         "status": "Confirmed"}])
    new = gw.signature([{"home_team": "STL", "away_team": "WSH", "side": "away", "goalie_name": "Clay Stevenson",
                         "status": "Confirmed"},
                        {"home_team": "STL", "away_team": "WSH", "side": "home", "goalie_name": "J. Binnington",
                         "status": "Confirmed"}])  # same goalie, different spelling: no change
    lines = gw.describe(old, new, {("STL", "WSH", "away"): "Charlie Lindgren"}, {("STL", "WSH", "away"): "Clay Stevenson"})
    assert lines == ["WSH @ STL: WSH Charlie Lindgren (Expected) -> Clay Stevenson (Confirmed)"]
