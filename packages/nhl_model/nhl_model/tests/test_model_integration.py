"""Model + LLM hooks outside the predictions page: scorecard (recaps), log upgrades, Zamboni skill and checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import scorecard as S

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def pre(**kw):
    base = {"game_pk": [1, 2, 3], "source": ["backtest"] * 3, "home_team": ["BOS", "NJD", "VGK"],
            "away_team": ["TOR", "CGY", "SJS"], "p_model": [0.60, 0.70, 0.45], "market_home": [0.58, np.nan, 0.40],
            "ou_line": [6.5, np.nan, 5.5], "p_over_model": [0.55, np.nan, 0.40], "p_over_market": [0.50, np.nan, 0.45]}
    base.update(kw)
    return pd.DataFrame(base)


RESULTS = pd.DataFrame({"game_pk": [1, 2, 3, 4], "home_score": [1, 4, 2, 3], "away_score": [3, 1, 4, 2]})


def test_grade_marks_favourites_upsets_and_totals():
    g = S.grade(pre(), RESULTS, w=0.1).set_index("game_pk")
    assert list(g.index) == [1, 2, 3]  # game 4 has no prediction
    assert g.loc[1, "favourite"] == "BOS" and not g.loc[1, "favourite_won"]        # TOR upset
    assert g.loc[2, "p_blend"] == pytest.approx(0.70)                               # no line: model only
    assert g.loc[3, "favourite"] == "SJS" and g.loc[3, "favourite_won"]             # away favourite won
    assert g.loc[1, "total_result"] == "under" and g.loc[1, "model_total_lean"] == "over"
    assert g.loc[1, "model_total_lean_right"] == 0.0 and g.loc[3, "total_result"] == "over"
    s = S.summarize(g)
    assert s["favourites_won"] == 2 and s["with_market"] == 2 and s["biggest_upset"]["winner"] == "TOR"


def test_prose_is_correct_and_can_leave_out_log_loss():
    s = S.summarize(S.grade(pre(), RESULTS, w=0.1))
    full, short = S.slate_prose(s), S.slate_prose(s, log_loss=False)
    assert "favourite won 2 and the underdog won 1" in full and "log loss" in full
    assert "log loss" not in short and "TOR" in short
    assert S.slate_prose({"games": 0}) == ""


def test_live_runs_take_priority_over_backtest(tmp_path):
    log = pd.DataFrame({"run_utc": ["2026-11-28T18:00:00Z", "2026-11-28T23:30:00Z", "2026-11-29T01:00:00Z"],
                        "game_pk": [1, 1, 1], "game_date": ["2026-11-29T00:00:00Z"] * 3,
                        "home_team": ["BOS"] * 3, "away_team": ["TOR"] * 3,
                        "pred_home_win_prob": [0.50, 0.52, 0.99], "market_home": [0.55] * 3})
    log.to_csv(tmp_path / "log.csv", index=False)
    pre().assign(game_date="2026-11-29T00:00:00Z").to_csv(tmp_path / "bt.csv", index=False)
    p = S.load_pregame(tmp_path / "log.csv", tmp_path / "bt.csv").set_index("game_pk")
    assert p.loc[1, "source"] == "live" and p.loc[1, "p_model"] == 0.52  # last run before puck drop, not after
    assert p.loc[2, "source"] == "backtest"


def test_log_with_an_old_header_is_upgraded_not_corrupted(tmp_path):
    import predict_tomorrow as PT

    old_cols = [c for c in PT.LOG_COLS if c not in ("goalie_name_home", "goalie_name_away")]
    pd.DataFrame([{c: 1 for c in old_cols}]).to_csv(tmp_path / "log.csv", index=False)
    PT.append_log(pd.DataFrame([{c: 2 for c in PT.LOG_COLS if c != "run_utc"}]), tmp_path / "log.csv")
    d = pd.read_csv(tmp_path / "log.csv")
    assert list(d.columns) == PT.LOG_COLS and len(d) == 2 and d["goalie_name_home"].isna().iloc[0]


def test_results_checks_catch_swapped_counts_and_verdicts():
    from dev.zamboni.picks_explainer import results_problems

    facts = "Pre-game favourites (blend) won 2 of 15; underdogs won 13."
    assert results_problems("Underdogs won 13 of 15, favourites just 2.", facts) == []
    assert results_problems("Favourites won 13 of 15 while underdogs took 2.", facts)
    assert results_problems("The model performed poorly.", facts)
    assert results_problems("The market did better.", facts)  # no line in these facts


def test_rewrite_keeps_only_grounded_replies(monkeypatch):
    from dev.zamboni import picks_explainer as PE

    monkeypatch.setattr(PE, "resolve_lm_studio_endpoint", lambda url: (url, True, "zamboni:latest"))
    prose = ("Of 15 graded games, the pre-game favourite won 2 and the underdog won 13. The biggest upset was SJS "
             "in VGK @ SJS, given a 32% chance before the game.")
    good = "Underdogs ruled with 13 wins out of 15! SJS stunned VGK @ SJS at just 32%."
    assert PE.rewrite_results(prose, post=lambda u, p: good)[0] == good
    assert PE.rewrite_results(prose, post=lambda u, p: "SJS won at 40%, a strong night for the model.")[0] is None


def test_guardrail_and_router_send_model_questions_to_the_model_skill():
    from dev.zamboni.guardrails import evaluate_hockey_guardrail as guard
    from dev.zamboni.router import route_query_decision

    for q in ("Who does the model like tonight?", "Any best bets tonight?", "How did the model do last night?"):
        assert guard(q).allowed
        d = route_query_decision(q)
        assert "model_predictions" in d.target_domains and d.intent == "DATA_QUERY"
    assert not guard("best bets for the NFL tonight").allowed
    assert "model_predictions" not in route_query_decision("How is xG calculated?").target_domains


def test_skill_reads_the_slate_and_leads_with_picks_for_bet_questions(tmp_path, monkeypatch):
    from dev.zamboni import model_skill as M

    day = "2030-01-05"
    pd.DataFrame([{"game_pk": 1, "home_team": "BOS", "away_team": "TOR", "pred_home_win_prob": 0.55,
                   "pred_home_win_prob_blend": 0.53, "market_home": 0.52, "dk_home": -110, "dk_away": -110,
                   "ou_line": 6.5, "pred_total_goals": 6.1, "p_over_model": 0.45, "p_over_market": 0.5,
                   "over_odds": -110, "under_odds": -110, "goalie_source_home": "Confirmed",
                   "goalie_source_away": "Confirmed", "already_final": False}]).to_csv(
        tmp_path / f"predictions_{day}.csv", index=False)
    monkeypatch.setattr(M, "OUT", str(tmp_path))
    monkeypatch.setattr(M, "_results", lambda d: pd.DataFrame())
    slate = M.model_predictions_skill({"date_str": day, "teams": [], "raw_query": "who wins"}).summary_markdown
    bets = M.model_predictions_skill({"date_str": day, "teams": [], "raw_query": "any bets"}).summary_markdown
    assert "BOS 53.0% to win" in slate and slate.index("TOR @ BOS") < slate.index("Top-picks screen")
    assert bets.index("Top-picks screen") < bets.index("TOR @ BOS")
    none = M.model_predictions_skill({"date_str": day, "teams": ["EDM"], "raw_query": ""}).summary_markdown
    assert "none of EDM play" in none
    assert M.relative_day("how did the model do last night") < M.relative_day("tonight") < M.relative_day("tomorrow")
