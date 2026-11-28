"""Tests for the market-benchmark fixes: odds parsing/repair, market loader, totals, history, CLV, injuries."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src" / "data" / "apinhle"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from odds_parse import DRAW, game_rows  # noqa: E402
from src.data import combine_history  # noqa: E402
from src.features import build_features  # noqa: E402
from src.injuries import parse_injuries  # noqa: E402
from src.market import wide, load_market  # noqa: E402
from src.models import OverModel  # noqa: E402

from .test_model_integrity import synthetic_schedule  # noqa: E402


def feed_game(gid=2026020001, start="2026-11-28T00:00:00Z", ml=(-130, 110), ou=(100, -120), ou_line="6.5",
              three=(130, 155), draw=300, puck=(190, -230), puck_q=("-1.5", "+1.5")):
    def side(i):
        return [
            {"description": "OVER_UNDER", "value": ou[i], "qualifier": ("O" if i == 0 else "U") + ou_line},
            {"description": "MONEY_LINE_3_WAY", "value": draw, "qualifier": "Draw"},
            {"description": "PUCK_LINE", "value": puck[i], "qualifier": puck_q[i]},
            {"description": "MONEY_LINE_2_WAY", "value": ml[i], "qualifier": ""},
            {"description": "MONEY_LINE_3_WAY", "value": three[i], "qualifier": ""},
        ]
    return {"gameId": gid, "gameType": 2, "startTimeUTC": start,
            "homeTeam": {"id": 12, "abbrev": "CAR", "odds": side(0)},
            "awayTeam": {"id": 13, "abbrev": "FLA", "odds": side(1)}}


def test_odds_parse_keeps_lines_and_separates_draw():
    rows = {r["odds_description"]: r for r in game_rows(feed_game(), last_updated="2026-11-27T20:00:00Z", partner="DK")}
    assert rows["MONEY_LINE_3_WAY"]["home_odds_value"] == 130 and rows["MONEY_LINE_3_WAY"]["away_odds_value"] == 155
    assert rows[DRAW]["home_odds_value"] == 300 == rows[DRAW]["away_odds_value"]
    assert rows["OVER_UNDER"]["line"] == 6.5
    assert rows["PUCK_LINE"]["line"] == -1.5
    flipped = {r["odds_description"]: r for r in game_rows(feed_game(puck_q=("+1.5", "-1.5")))}
    assert flipped["PUCK_LINE"]["line"] == 1.5


def test_repair_restores_qualifiers_and_fixes_draw_rows(tmp_path):
    from repair_odds import repair

    g = feed_game()
    (tmp_path / "x.json").write_text(json.dumps([g]))
    old = pd.DataFrame([
        {"gameType": 2, "gameid": g["gameId"], "odds_description": "MONEY_LINE_3_WAY", "home_odds_value": 300.0,
         "away_odds_value": 300.0, "bettingPartner": "DK", "startTimeUTC": g["startTimeUTC"],
         "lastUpdatedUTC": "2026-11-27T20:00:00Z"},  # the old bug: draw price stored as the team price
        {"gameType": 2, "gameid": g["gameId"], "odds_description": "OVER_UNDER", "home_odds_value": 100.0,
         "away_odds_value": -120.0, "bettingPartner": "DK", "startTimeUTC": g["startTimeUTC"],
         "lastUpdatedUTC": "2026-11-27T20:00:00Z"},
    ])
    old.to_csv(tmp_path / "x.csv", index=False)
    res, st = repair(tmp_path / "x.csv", tmp_path / "x.json")
    r = res.set_index("odds_description")
    assert st["draw_fixed"] == 1 and st["unmatched"] == 0
    assert r.loc["MONEY_LINE_3_WAY", "home_odds_value"] == 130
    assert r.loc[DRAW, "home_odds_value"] == 300
    assert r.loc["OVER_UNDER", "line"] == 6.5
    assert (res["lastUpdatedUTC"] == "2026-11-27T20:00:00Z").all()  # timestamps preserved


def test_market_loader_drops_in_game_prices_and_maps_over_under(tmp_path):
    pre = game_rows(feed_game(gid=1), last_updated="2026-11-27T23:00:00Z", partner="DK")
    ingame = game_rows(feed_game(gid=2, ml=(-1000, 600)), last_updated="2026-11-28T01:00:00Z", partner="DK")
    pd.DataFrame(pre + ingame).to_csv(tmp_path / "2026_odds_US.csv", index=False)
    m = load_market(tmp_path, "US").set_index("game_pk")
    assert list(m.index) == [1]
    assert m.loc[1, "ou_line"] == 6.5
    over, under = 1 / 2.0, 1 / (1 + 100 / 120)
    assert m.loc[1, "p_over_market"] == pytest.approx(over / (over + under))
    assert 0.5 < m.loc[1, "p_market"] < 0.6
    assert m.loc[1, "lead_hours"] == pytest.approx(1.0)


def test_league_goals_rate_is_prior_only():
    df = synthetic_schedule()
    a = build_features(df).set_index("game_pk")["league_goals_rate"]
    df2 = df.copy()
    df2.loc[300, ["home_score", "away_score"]] = [15.0, 14.0]
    b = build_features(df2).set_index("game_pk")["league_goals_rate"]
    pk = df.loc[300, "game_pk"]
    assert a.loc[pk] == b.loc[pk]
    assert not np.allclose(a.loc[pk + 1:], b.loc[pk + 1:])


def test_over_model_is_monotone_in_the_line():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=2000)})
    total = rng.poisson(np.exp(1.8 + 0.1 * X["x"]))
    m = OverModel().fit(X, total)
    p = np.c_[[m.predict_over(X.head(50), L) for L in (4.5, 5.5, 6.5, 7.5)]]
    assert (np.diff(p, axis=0) < 0).all()
    mixed = m.predict_over(X.head(4), np.array([5.5, 6.5, 8.5, np.nan]))
    assert np.isnan(mixed[3]) and mixed[2] == pytest.approx(m.predict_over(X.iloc[[2]], 7.5)[0])


def test_combine_history_prefers_api_rows_and_recomputes_season():
    box = pd.DataFrame({"game_pk": [1, 2], "season": [2024, 2024], "game_type": [2, 2],
                        "game_date": pd.to_datetime(["2024-10-10", "2024-10-11"], utc=True),
                        "home_team": ["AAA", "BBB"], "away_team": ["BBB", "AAA"],
                        "home_score": [3.0, 2.0], "away_score": [1.0, np.nan]})
    api = pd.DataFrame({"game_pk": [2, 3], "game_date": ["2024-10-11T23:00:00Z", "2025-10-12T23:00:00Z"],
                        "home_team": ["BBB", "AAA"], "away_team": ["AAA", "BBB"],
                        "home_score": [4.0, None], "away_score": [2.0, None], "game_type": [2, None]})
    d = combine_history(box, api).set_index("game_pk")
    assert d.loc[2, "home_score"] == 4.0
    assert list(d["season"]) == [2024, 2024, 2025]
    assert d.loc[3, "game_type"] == 0  # derived from game_pk when the API omits it


def test_clv_measures_line_movement_toward_the_model(tmp_path, monkeypatch):
    import clv_report

    log = pd.DataFrame({
        "run_utc": ["2026-11-27T15:00:00Z"] * 2, "game_pk": [1, 2],
        "game_date": ["2026-11-28T00:00:00Z"] * 2, "away_team": ["A", "C"], "home_team": ["B", "D"],
        "pred_home_win_prob": [0.60, 0.40], "pred_home_win_prob_blend": [0.53, 0.49], "market_home": [0.52, 0.50],
        "odds_updated_utc": ["2026-11-27T14:30:00Z"] * 2})
    log.to_csv(tmp_path / "log.csv", index=False)
    close = pd.DataFrame({"game_pk": [1, 2], "p_market": [0.56, 0.47], "lead_hours": [0.5, 0.5],
                          "odds_updated_utc": ["2026-11-27T23:30:00Z"] * 2})
    games = pd.DataFrame({"game_pk": [1, 2], "home_score": [3.0, 1.0], "away_score": [2.0, 4.0]})
    monkeypatch.setattr(clv_report, "load_market", lambda *a, **k: close)
    monkeypatch.setattr(clv_report, "load_box_games", lambda *a, **k: games)
    d = clv_report.build(tmp_path / "log.csv")
    side = np.sign(d["pred_home_win_prob"] - d["market_home"])
    clv = side * (d["close_home"] - d["market_home"])
    assert clv.tolist() == pytest.approx([0.04, 0.03])
    assert d["home_win"].tolist() == [1.0, 0.0]


def test_injuries_map_espn_codes_to_nhl_tricodes():
    data = {"injuries": [{"displayName": "New Jersey Devils", "injuries": [
        {"status": "Out", "date": "2026-11-27T17:05Z", "shortComment": "out",
         "details": {"type": "Knee", "returnDate": "2026-12-01"},
         "athlete": {"displayName": "Some Player", "position": {"abbreviation": "C"},
                     "team": {"abbreviation": "NJ"}}}]}]}
    d = parse_injuries(data)
    assert d.loc[0, "team"] == "NJD" and d.loc[0, "status"] == "Out" and d.loc[0, "return_date"] == "2026-12-01"


def test_market_wide_handles_missing_lines():
    rows = [r for r in game_rows(feed_game()) if r["odds_description"] == "MONEY_LINE_2_WAY"]
    m = wide(pd.DataFrame(rows))
    assert len(m) == 1 and np.isnan(m.loc[0, "ou_line"])
