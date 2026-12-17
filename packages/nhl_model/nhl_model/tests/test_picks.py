"""Top-picks screen (src/picks.py) and the Zamboni explainer's grounding check (dev/zamboni/picks_explainer.py)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import picks as P

REPO = Path(__file__).resolve().parents[4]


def slate(**kw):
    row = {"game_pk": 1, "home_team": "CAR", "away_team": "FLA", "pred_home_win_prob": 0.55, "market_home": 0.50,
           "dk_home": -110, "dk_away": -110, "ou_line": 6.5, "p_over_market": 0.50, "p_over_model": 0.56,
           "over_odds": -110, "under_odds": -110, "already_final": False,
           "goalie_source_home": "Confirmed", "goalie_source_away": "Confirmed"}
    row.update(kw)
    return pd.DataFrame([row])


def test_zero_weight_never_qualifies_because_of_the_margin():
    c = P.candidates(slate(), w_ml=0.0, w_tot=0.0)
    assert len(c) == 4 and not c["qualifies"].any()
    assert (c["ev"] < 0).all()  # market-only probability at a -110/-110 price loses the margin
    assert P.top_picks(c).empty and len(P.closest(c)) == 1


def test_qualifies_only_inside_the_news_filter_with_known_goalies():
    ok = P.candidates(slate(pred_home_win_prob=0.57), w_ml=0.9, w_tot=0.0)
    best = P.top_picks(ok)
    assert list(best["pick"]) == ["CAR ML"] and best.loc[0, "ev"] >= P.MIN_EV
    big = P.candidates(slate(pred_home_win_prob=0.65), w_ml=0.9, w_tot=0.0)
    assert not big["qualifies"].any() and "check news" in big.loc[0, "status"]
    for src in ("projected", "Expected", "Likely", "Unconfirmed"):
        proj = P.candidates(slate(pred_home_win_prob=0.57, goalie_source_away=src), w_ml=0.9, w_tot=0.0)
        assert not proj["qualifies"].any() and "goalie" in proj.loc[0, "status"]
    fin = P.candidates(slate(pred_home_win_prob=0.57, already_final=True), w_ml=0.9, w_tot=0.0)
    assert not fin["qualifies"].any()
    live = P.candidates(slate(pred_home_win_prob=0.57, started=True), w_ml=0.9, w_tot=0.0)
    assert not live["qualifies"].any() and (live["status"] == "game already started").all()


def test_started_games_leave_picks_and_callouts_together():
    """A tag on a game in progress would sit on Favorites & value while Top picks dropped it."""
    row = dict(market_home=0.70, pred_home_win_prob=0.76, dk_home=-230, dk_away=190)
    assert list(P.callouts(P.candidates(slate(**row), 0.1, 0.0))["Moneyline"]["favorites"]["pick"]) == ["CAR ML"]
    co = P.callouts(P.candidates(slate(started=True, **row), 0.1, 0.0))
    assert all(d[k].empty for d in co.values() for k in d)


def test_missing_prices_are_skipped():
    c = P.candidates(slate(dk_home=float("nan"), over_odds=float("nan")), 0.1, 0.1)
    assert c.empty


def test_required_gap_explains_empty_slates():
    assert P.required_model_gap(0.1) == pytest.approx(0.30, abs=0.01)
    assert P.required_model_gap(0.1) > P.FLAG_GAP  # with a 10% weight the bar is unreachable inside the filter
    assert P.required_model_gap(0.0) == float("inf")


def test_tag_rules():
    assert P.tag("Moneyline", 0.70, 0.05, 0.03) == "fav_value"
    assert P.tag("Moneyline", 0.70, 0.01, 0.01) == "favorite"
    assert P.tag("Moneyline", 0.70, -0.04, -0.03) == "avoid"
    assert P.tag("Moneyline", 0.45, 0.05, 0.05) == "value"
    assert P.tag("Moneyline", 0.45, 0.10, 0.09) == "news"  # big edge from a model far off the market
    assert P.tag("Moneyline", 0.58, 0.01, 0.01) == ""
    assert P.tag("Total", 0.56, 0.01, 0.01) == "favorite"  # totals use the lower favorite bar
    assert P.tag("Moneyline", 0.56, 0.01, 0.01) == ""


def test_callouts_and_correlation():
    rows = pd.concat([
        # CAR big favorite, model edge on the price; over has value too -> correlated
        slate(game_pk=1, market_home=0.70, pred_home_win_prob=0.76, dk_home=-230, dk_away=190,
              p_over_market=0.48, p_over_model=0.54, over_odds=105, under_odds=-125),
        # NYR favorite priced past the model -> avoid
        slate(game_pk=2, home_team="NYR", away_team="CGY", market_home=0.66, pred_home_win_prob=0.62,
              dk_home=-205, dk_away=170),
        # final game is ignored
        slate(game_pk=3, home_team="BOS", away_team="VAN", market_home=0.72, pred_home_win_prob=0.78,
              dk_home=-250, dk_away=205, already_final=True),
    ])
    c = P.candidates(rows, w_ml=0.1, w_tot=0.0)
    assert {"model_edge", "tag"} <= set(c.columns)
    car = c.set_index("pick").loc["CAR ML"]
    assert car["model_edge"] == pytest.approx(0.76 - 230 / 330) and car["tag"] == "fav_value"
    co = P.callouts(c)
    assert list(co["Moneyline"]["favorites"]["pick"]) == ["CAR ML"]
    assert list(co["Moneyline"]["value"]["pick"]) == ["CAR ML"]
    assert list(co["Moneyline"]["avoid"]["pick"]) == ["NYR ML"]
    assert list(co["Total"]["value"]["pick"]) == ["Over 6.5"]
    assert P.correlated(co) == ["FLA @ CAR"]
    empty = P.callouts(P.candidates(slate(dk_home=float("nan"), over_odds=float("nan")), 0.1, 0.1))
    assert all(d[k].empty for d in empty.values() for k in d) and P.correlated(empty) == []


def _explainer():
    sys.path.insert(0, str(REPO))
    from dev.zamboni import picks_explainer
    return picks_explainer


FACTS = ("Slate: today's games on 2026-11-28.\nQualifying picks: 0.\n"
         "Bar: expected value of at least 2% at the DraftKings price.\n"
         "Closest: ANA @ LAK ANA ML at +120, EV -1.9% (model 10 pts off the market: check news, not a bet).\n"
         "Closest: EDM @ SEA SEA ML at +142, EV -2.6% (EV -2.6% below the 2% bar).")


def test_grounding_rejects_numbers_moved_between_games():
    ex = _explainer()
    assert ex.check("No picks tonight. ANA @ LAK was closest at -1.9% EV, below the 2% bar.", FACTS, 0) == []
    assert ex.check("SEA ML was closest at -1.9% EV.", FACTS, 0)            # ANA's number on SEA
    assert ex.check("The model was 8 points off for EDM @ SEA.", FACTS, 0)   # single digits count too
    assert ex.check("Take ANA tonight at +120.", FACTS, 0)                   # no picks, so no pick talk


def test_explain_retries_then_falls_back(monkeypatch):
    ex = _explainer()
    monkeypatch.setattr(ex, "resolve_lm_studio_endpoint", lambda url: (url, True, "zamboni:latest"))
    replies = iter(["SEA was 8 points off.", "No pick qualified; ANA @ LAK came closest at -1.9%."])
    text, status = ex.explain(FACTS, 0, post=lambda url, payload: next(replies))
    assert text.startswith("No pick") and "grounded" in status
    text, status = ex.explain(FACTS, 0, post=lambda url, payload: "SEA was 8 points off.")
    assert text is None and "dropped" in status
    monkeypatch.setattr(ex, "resolve_lm_studio_endpoint", lambda url: (url, False, None))
    assert ex.explain(FACTS, 0)[0] is None
