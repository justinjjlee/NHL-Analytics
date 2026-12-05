"""DraftKings prices from ESPN (src/espn_odds.py) and their join to prop projections (props.attach_prices)."""
import numpy as np
import pandas as pd
import pytest

from src import espn_odds as E
from src import props as PR


def item(name, aid, price, target=None, open_=None, order_hint=None):
    i = {"type": {"name": name}, "athlete": {"$ref": f"http://x/seasons/2027/athletes/{aid}?lang=en"},
         "odds": {"american": {"value": price, "open": open_ or price}}, "lastUpdated": "2026-12-05T10:00Z",
         "current": {"target": {"value": target}} if target is not None else {}}
    return i


def test_american_and_implied():
    assert E.american("+150") == 150 and E.american("-120") == -120 and E.american("EVEN") == 100
    assert np.isnan(E.american("n/a"))
    assert E.implied([100, -300, 300]) == pytest.approx([0.5, 0.75, 0.25])


def test_parse_two_sided_pairs_milestones_and_anytime():
    items = [
        item("Total Shots on Goal", 1, "+115", 3.5), item("Total Shots on Goal", 1, "-155", 3.5),   # over first
        item("Shots on Goal Milestones", 1, "+120", 4.0),                                         # 4+ = o3.5
        item("Shots on Goal Milestones", 1, "-400", 2.0),                                         # 2+ = o1.5
        item("Anytime Goalscorer", 1, "+300"), item("Goals Milestones", 1, "+310", 1.0),          # both o0.5
        item("Total Saves", 9, "-135", 21.5), item("Total Saves", 9, "+100", 21.5),
        item("First Goalscorer", 1, "+900"),                                                       # ignored
    ]
    b = E.parse_prop_items(items).set_index(["espn_id", "stat", "line"]).sort_index()
    sog = b.loc[("1", "sog", 3.5)]
    assert sog["two_sided"] and sog["over_price"] == 115 and sog["under_price"] == -155
    po, pu = E.implied(115), E.implied(-155)
    assert sog["p_over_market"] == pytest.approx(po / (po + pu))           # margin removed
    assert not b.loc[("1", "sog", 1.5), "two_sided"]
    assert b.loc[("1", "sog", 1.5), "p_over_market"] == pytest.approx(0.8)  # one-sided keeps the margin
    assert b.loc[("1", "goals", 0.5), "over_price"] == 300                  # anytime listed first wins
    assert len(b.loc[("1", "goals")]) == 1
    assert b.loc[("9", "saves", 21.5), "over_price"] == -135
    assert len(b) == 4


def test_parse_swaps_or_drops_pairs_the_milestone_contradicts():
    swapped = [item("Total Points", 2, "-250", 0.5), item("Total Points", 2, "+190", 0.5),
               item("Points Milestones", 2, "+200", 1.0)]
    b = E.parse_prop_items(swapped).iloc[0]
    assert b["over_price"] == 190 and b["under_price"] == -250
    nonsense = [item("Total Points", 3, "-110", 0.5), item("Total Points", 3, "-110", 0.5),
                item("Points Milestones", 3, "+900", 1.0)]
    assert (E.parse_prop_items(nonsense)["two_sided"] == False).all()  # noqa: E712  (pair dropped)


def test_game_lines_feed_market_wide():
    from src.market import wide

    ev = {"id": "401", "date": "2026-12-05T18:00Z", "competitions": [{
        "status": {"type": {"state": "pre"}},
        "competitors": [{"homeAway": "home", "team": {"abbreviation": "LA", "id": "8"}},
                        {"homeAway": "away", "team": {"abbreviation": "UTAH", "id": "129"}}],
        "odds": [{"provider": {"id": "100"},
                  "moneyline": {"home": {"close": {"odds": "-115"}}, "away": {"close": {"odds": "-105"}}},
                  "total": {"over": {"close": {"line": "o6.5", "odds": "+100"}},
                            "under": {"close": {"line": "u6.5", "odds": "-120"}}},
                  "pointSpread": {"home": {"close": {"line": "-1.5", "odds": "+210"}},
                                  "away": {"close": {"line": "+1.5", "odds": "-258"}}}}]}]}
    slate = pd.DataFrame({"game_pk": [2026020474], "home_team": ["LAK"], "away_team": ["UTA"]})
    games = E.match_games([ev], slate)
    assert games == {"401": 2026020474}
    w = wide(E.game_line_rows([ev], games, "2026-12-05T16:00:00Z")).iloc[0]
    assert w["home_odds_value"] == -115 and w["ou_line"] == 6.5 and w["over_odds"] == 100
    assert w["puck_line_home"] == -1.5
    assert 0.5 < w["p_market"] < 0.52
    ev["competitions"][0]["status"]["type"]["state"] = "in"     # started games are skipped
    assert E.game_line_rows([ev], games, "x").empty


def test_attach_prices_matches_names_and_prices_any_line():
    proj = pd.DataFrame({"game_pk": [1, 1, 1, 1], "team": ["AAA", "AAA", "AAA", "BBB"],
                         "playerId": [10, 11, 12, 20], "name": ["P. Zacha", "J. Smith", "J. Smith", "G. Keeper"],
                         "position": ["C", "C", "D", "G"], "sog_mean": [2.6, 1.0, 1.0, np.nan],
                         "sog_disp": [0.05] * 4, "saves_mean": [np.nan] * 3 + [25.0], "saves_disp": [0.02] * 4})
    book = pd.DataFrame({"game_pk": [1, 1, 1], "team": ["AAA", "AAA", "BBB"], "espn_id": ["a", "b", "c"],
                         "espn_name": ["Pavel Zacha", "John Smith", "Goal Keeper"], "stat": ["sog", "sog", "saves"],
                         "line": [2.5, 1.5, 24.5], "two_sided": [True, True, True],
                         "over_price": [120.0, -110.0, -110.0], "under_price": [-150.0, -110.0, -110.0],
                         "p_over_market": [0.44, 0.5, 0.5], "over_open": [110.0, -110.0, -110.0],
                         "updated_utc": ["t"] * 3})
    out = PR.attach_prices(proj, book).set_index("playerId")
    assert set(out.index) == {10, 20}                       # two "J. Smith" on AAA: ambiguous, dropped
    assert out.loc[10, "p_over_model"] == pytest.approx(float(PR.p_over(2.6, 2.5, 0.05)), abs=1e-4)
    assert out.loc[10, "edge"] == pytest.approx(out.loc[10, "p_over_model"] - 0.44, abs=1e-4)
    assert out.loc[10, "ev_over"] == pytest.approx(out.loc[10, "p_over_model"] * 2.2 - 1, abs=1e-4)
    assert out.loc[20, "p_over_model"] == pytest.approx(float(PR.p_over(25.0, 24.5, 0.02)), abs=1e-4)
    assert PR.attach_prices(proj, book.iloc[0:0]).empty
