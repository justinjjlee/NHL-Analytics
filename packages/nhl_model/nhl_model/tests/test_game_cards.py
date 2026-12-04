"""Game cards on the Model Predictions page (app/exe/game_cards.py)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "app"))
from exe import game_cards as GC  # noqa: E402


def row(**kw):
    r = {"game_pk": 1, "away_team": "CGY", "home_team": "NYR", "game_date": "2026-11-29T00:00:00Z",
         "pred_home_win_prob": 0.601, "pred_home_win_prob_blend": 0.594, "market_home": 0.593,
         "dk_home": -162, "dk_away": 136, "pred_total_goals": 6.0, "pred_goal_diff": 0.6, "ou_line": 5.5,
         "over_odds": -125, "under_odds": 105, "p_over_model": 0.52, "p_over_market": 0.53,
         "goalie_name_home": "Joonas Korpisalo", "goalie_source_home": "Likely", "goalie_name_away": "Dustin Wolf",
         "goalie_source_away": "Expected", "odds_updated_utc": "2026-11-28T23:30:00Z", "final": False}
    r.update(kw)
    return pd.Series(r)


def test_fair_price_and_projected_score():
    assert GC.american(0.594) == "-146" and GC.american(0.406) == "+146" and GC.american(float("nan")) == "–"
    assert GC.projected_score(row()) == (2.7, 3.3)
    assert GC.best([("A", -110), ("B", -105), ("C", -120)]) == ("B", -105)
    assert GC.best([("A", 130), ("B", 140)]) == ("B", 140)


def test_card_shows_core_numbers_and_no_pick_by_default():
    h = GC.card_html(row(), {})
    for s in ("Flames", "Rangers", "2.70", "3.30", "59.4%", "-146", "+136", "-162", "Over 5.5", "Likely",
              "assets.nhle.com/logos/nhl/svg/NYR_light.svg"):
        assert s in h, s
    assert "PICK" not in h and "CHECK NEWS" not in h
    assert "NYR_dark.svg" in GC.card_html(row(), {}, theme="dark")


def test_pick_and_news_badges():
    picks = {(1, "NYR ML"): {"qualifies": True, "ev": 0.031}, (1, "Over 5.5"): {"qualifies": True, "ev": 0.025}}
    h = GC.card_html(row(), picks)
    assert "◆ PICK · EV +3.1%" in h and "◆ PICK · EV +2.5%" in h
    assert "CHECK NEWS" in GC.card_html(row(pred_home_win_prob=0.70), {})


def test_missing_line_and_escaping():
    h = GC.card_html(row(dk_home=float("nan"), dk_away=float("nan"), ou_line=float("nan"),
                         goalie_name_home="<b>x</b>", odds_updated_utc=float("nan")), {})
    assert "NO LINE" in h and "TOTAL" not in h and "<b>x</b>" not in h and "&lt;b&gt;x" in h


def test_callout_chips():
    picks = {(1, "NYR ML"): {"qualifies": False, "ev": -0.02, "tag": "fav_value", "p_blend": 0.62,
                             "model_edge": 0.05},
             (1, "CGY ML"): {"qualifies": False, "ev": -0.02, "tag": ""},
             (1, "Under 5.5"): {"qualifies": False, "ev": -0.02, "tag": "value", "p_blend": 0.47,
                                "model_edge": 0.045}}
    h = GC.card_html(row(), picks)
    assert "FAV + VALUE" in h and "💰 VALUE" in h and "model edge +5.0%" in h
    assert "OVERPRICED" in GC.card_html(row(), {(1, "NYR ML"): {"qualifies": False, "ev": -0.03, "tag": "avoid"}})
    assert GC.tag_chip(None) == "" and GC.tag_chip({"tag": "news"}) == ""
