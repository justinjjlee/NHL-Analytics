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


def test_missing_prices_are_skipped():
    c = P.candidates(slate(dk_home=float("nan"), over_odds=float("nan")), 0.1, 0.1)
    assert c.empty


def test_required_gap_explains_empty_slates():
    assert P.required_model_gap(0.1) == pytest.approx(0.30, abs=0.01)
    assert P.required_model_gap(0.1) > P.FLAG_GAP  # with a 10% weight the bar is unreachable inside the filter
    assert P.required_model_gap(0.0) == float("inf")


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
