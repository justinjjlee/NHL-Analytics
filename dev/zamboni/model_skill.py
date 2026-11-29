"""Agent Zamboni skill: the prediction model (packages/nhl_model) as a deterministic data source.

Answers "who does the model like tonight", "any picks", "how did the model do on <date>",
"what about TOR" from the same files the Model Predictions page uses:
  * outputs/predictions_<date>.csv  (slate predictions, market line, goalies)
  * src/picks.py                    (top-picks screen; usually zero picks, with the reasons)
  * src/scorecard.py                (pre-game vs result, live log first, backtest otherwise)
The LLM only summarizes this skill's markdown, under the synthesizer's grounding checks.
"""
from __future__ import annotations

import glob
import importlib
import importlib.util
import json
import os
import sys
from typing import Any, Dict, Optional

import pandas as pd

from .models import ComputeSkillResult

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PKG = os.path.join(ROOT, "packages", "nhl_model", "nhl_model")
OUT = os.path.join(ROOT, "outputs")
BOX = os.path.join(ROOT, "latest", "box")
KEYWORDS = (
    "predict", "prediction", "predictions", "projection", "win probability", "win chance", "chance to win",
    "chances", "who will win", "who wins", "model like", "model's", "model pick", "pick", "picks", "best bet",
    "bets", "bet ", "tonight", "today's games", "upset", "favourite", "favorite", "underdog", "starting goalie",
    "starters", "starter", "how did the model", "model do", "pronostic", "prédiction", "ce soir", "favori",
)


def matches(query: str) -> bool:
    q = (query or "").lower()
    return any(k in q for k in KEYWORDS)


def _mod(sub: str):
    name = "nhl_model_src"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(PKG, "src", "__init__.py"),
                                                      submodule_search_locations=[os.path.join(PKG, "src")])
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return importlib.import_module(f"{name}.{sub}")


def _card() -> dict:
    try:
        with open(os.path.join(PKG, "model_card.json")) as f:
            return json.load(f)
    except Exception:
        return {}


def _pct(x) -> str:
    return f"{100 * x:.1f}%" if pd.notna(x) else "n/a"


def _today() -> str:
    return pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")


def relative_day(query: str) -> str:
    """'yesterday' / 'last night' / 'tomorrow' relative to today in Eastern time; default today."""
    q = (query or "").lower()
    today = pd.Timestamp.now(tz="America/New_York").normalize()
    if any(k in q for k in ("yesterday", "last night", "hier")):
        today -= pd.Timedelta(days=1)
    elif any(k in q for k in ("tomorrow", "demain")):
        today += pd.Timedelta(days=1)
    return today.strftime("%Y-%m-%d")


def _results(day: str) -> pd.DataFrame:
    """Final scores for an Eastern date from latest/box (empty if not there yet)."""
    try:
        season = int(day[:4]) if int(day[5:7]) >= 8 else int(day[:4]) - 1
        g = _mod("data").load_box_games(BOX, season, season)
    except Exception:
        return pd.DataFrame()
    local = pd.to_datetime(g["game_date"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return g[local == day]


def slate_section(day: str, teams, picks_first: bool = False) -> Optional[str]:
    path = os.path.join(OUT, f"predictions_{day}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if teams:
        df = df[df["home_team"].isin(teams) | df["away_team"].isin(teams)]
    if df.empty:
        return f"**Model predictions {day}:** none of {', '.join(teams)} play on this slate."
    card = _card()
    w, w_tot = float(card.get("blend_weight_model", 0.1)), float(card.get("blend_weight_totals", 0.0))
    P = _mod("picks")
    lines = [f"**Model predictions for {day}** (`outputs/predictions_{day}.csv`). Headline = market price "
             f"blended with {w:.0%} model weight; the model has shown no edge over the market."]
    for _, r in df.iterrows():
        home = r.get("pred_home_win_prob_blend")
        if pd.isna(home):
            home = r["pred_home_win_prob"]
        gap = r["pred_home_win_prob"] - r["market_home"] if pd.notna(r.get("market_home")) else None
        s = (f"- **{r['away_team']} @ {r['home_team']}**: {r['home_team']} {_pct(home)} to win "
             f"(market {_pct(r.get('market_home'))}, model {_pct(r['pred_home_win_prob'])})")
        if gap is not None and abs(gap) >= P.FLAG_GAP:
            s += f", model {100 * abs(gap):.1f} pts off the market: check news"
        if pd.notna(r.get("ou_line")):
            s += f"; total line {r['ou_line']:g}, model total {r['pred_total_goals']:.2f}"
        g_h, g_a = r.get("goalie_name_home"), r.get("goalie_name_away")
        if isinstance(g_h, str) or isinstance(g_a, str):
            s += (f"; goalies {g_a if isinstance(g_a, str) else 'TBD'} ({r.get('goalie_source_away', '')}) vs "
                  f"{g_h if isinstance(g_h, str) else 'TBD'} ({r.get('goalie_source_home', '')})")
        lines.append(s + ".")
    cand = P.candidates(df, w, w_tot)
    picks = P.top_picks(cand, 5)
    n_games = len(lines)
    if len(picks):
        lines.append(f"**Top-picks screen:** {len(picks)} side(s) clear the {100 * P.MIN_EV:.0f}% EV bar:")
        lines += [f"- {p['pick']} ({p['matchup']}) at {p['price']:+d}, EV {100 * p['ev']:+.1f}%" for _, p in picks.iterrows()]
    elif len(cand):
        best = P.closest(cand, 1).iloc[0]
        lines.append(f"**Top-picks screen:** no side clears the {100 * P.MIN_EV:.0f}% EV bar. Closest: {best['pick']} "
                     f"({best['matchup']}) at EV {100 * best['ev']:+.1f}%, {best['status']}. With a {w:.0%} model "
                     f"weight the model would need about {100 * P.required_model_gap(w):.0f} pts of disagreement "
                     "at a -110 line.")
    if picks_first and len(lines) > n_games:  # "any picks?" -> lead with the screen, then the games
        lines = [lines[0]] + lines[n_games:] + lines[1:n_games]
    return "\n".join(lines)


def results_section(day: str, teams) -> Optional[str]:
    res = _results(day)
    if res.empty:
        return None
    sc = _mod("scorecard")
    g = sc.grade(sc.load_pregame(), res, w=float(_card().get("blend_weight_model", 0.1)))
    if teams:
        g = g[g["home_team"].isin(teams) | g["away_team"].isin(teams)]
    if g.empty:
        return None
    facts = sc.slate_facts(sc.summarize(g), g, day)
    head, *games = facts.splitlines()
    return "\n".join([f"**Pre-game model vs result, {day}:** {head}"] + [f"- {l}" for l in games])


def model_predictions_skill(entities: Dict[str, Any]) -> Optional[ComputeSkillResult]:
    day = entities.get("date_str") or relative_day(entities.get("raw_query", ""))
    teams = entities.get("teams") or []
    parts = []
    try:
        res = results_section(day, teams)
        q = (entities.get("raw_query") or "").lower()
        sl = slate_section(day, teams, picks_first=any(k in q for k in ("pick", "bet")))
    except Exception as exc:  # model files missing or unreadable: no skill output, never a crash
        return ComputeSkillResult(skill_name="skill_model_predictions", title="NHL Prediction Model",
                                  dataset_source="packages/nhl_model", summary_markdown=f"Model data unavailable: {exc}")
    if sl:
        parts.append(sl)
    if res:
        parts.append(res)
    if not parts:
        files = sorted(glob.glob(os.path.join(OUT, "predictions_*.csv")))
        latest = os.path.basename(files[-1])[12:22] if files else None
        parts.append(f"No model predictions or graded results for {day}."
                     + (f" Latest predictions: {latest}." if latest else ""))
    return ComputeSkillResult(
        skill_name="skill_model_predictions", title="NHL Prediction Model (market-anchored)",
        dataset_source="outputs/predictions_<date>.csv + packages/nhl_model (picks, scorecard)",
        summary_markdown="\n\n".join(parts), query_params={"date": day, "teams": teams})
