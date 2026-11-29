"""Pre-game model vs result: what the model and market said before puck drop, graded against the final.

Pre-game source, per game, best first:
  1. live  - the last run before puck drop in outputs/prediction_log.csv (what the page showed)
  2. backtest - backtest_predictions.csv: walk-forward, trained only on earlier seasons, actual starters

Used by the Game Recaps page, the Model Predictions page (results column) and Agent Zamboni.
Nothing here calls an LLM; slate_facts()/game_facts() produce the plain-text evidence an LLM may cite.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
LOG = REPO / "outputs" / "prediction_log.csv"
BACKTEST = PKG / "backtest_predictions.csv"
COIN_FLIP = 0.53  # favourites below this are described as coin flips, not upsets
COLS = ["game_pk", "source", "run_utc", "game_date", "home_team", "away_team", "p_model", "market_home",
        "dk_home", "dk_away", "pred_total_goals", "ou_line", "p_over_model", "p_over_market",
        "goalie_name_home", "goalie_source_home", "goalie_name_away", "goalie_source_away"]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(p_market, p_model, w):
    """Logit blend; where the market is missing the blend falls back to the model."""
    pm, pd_ = np.asarray(p_market, float), np.asarray(p_model, float)
    b = 1 / (1 + np.exp(-((1 - w) * _logit(pm) + w * _logit(pd_))))
    return np.where(np.isnan(pm), pd_, b)


def load_pregame(log_path=LOG, backtest_path=BACKTEST) -> pd.DataFrame:
    frames = []
    try:
        log = pd.read_csv(log_path)
        log["run_utc"] = pd.to_datetime(log["run_utc"], utc=True)
        log["game_date"] = pd.to_datetime(log["game_date"], utc=True)
        log = log[log["run_utc"] < log["game_date"]].sort_values("run_utc").drop_duplicates("game_pk", keep="last")
        frames.append(log.rename(columns={"pred_home_win_prob": "p_model"}).assign(source="live"))
    except (FileNotFoundError, KeyError, ValueError):
        pass
    try:
        bt = pd.read_csv(backtest_path)
        bt["game_date"] = pd.to_datetime(bt["game_date"], utc=True)
        frames.append(bt.assign(source="backtest", run_utc=pd.NaT))
    except (FileNotFoundError, ValueError):
        pass
    if not frames:
        return pd.DataFrame(columns=COLS)
    out = pd.concat([f.reindex(columns=COLS) for f in frames], ignore_index=True)
    return out.drop_duplicates("game_pk", keep="first").reset_index(drop=True)  # live first


def grade(pre: pd.DataFrame, results: pd.DataFrame, w: float = 0.1) -> pd.DataFrame:
    """results: game_pk, home_score, away_score (+ optional home_team/away_team/period_ending).
    One row per game that has both a pre-game prediction and a final score."""
    r = results.dropna(subset=["home_score", "away_score"]).copy()
    keep = [c for c in ("game_pk", "home_score", "away_score", "period_ending") if c in r]
    g = pre.merge(r[keep], on="game_pk", how="inner")
    if g.empty:
        return g.assign(p_blend=[], home_win=[])
    g["home_score"], g["away_score"] = g["home_score"].astype(float), g["away_score"].astype(float)
    g["p_blend"] = blend(g["market_home"], g["p_model"], w)
    g["home_win"] = (g["home_score"] > g["away_score"]).astype(int)
    g["winner"] = np.where(g["home_win"] == 1, g["home_team"], g["away_team"])
    g["p_winner_blend"] = np.where(g["home_win"] == 1, g["p_blend"], 1 - g["p_blend"])
    g["favourite"] = np.where(g["p_blend"] >= 0.5, g["home_team"], g["away_team"])
    g["favourite_won"] = g["favourite"] == g["winner"]
    gap = g["p_model"] - g["market_home"]
    g["model_side"] = np.where(gap > 0, g["home_team"], np.where(gap < 0, g["away_team"], None))
    g["model_side_won"] = np.where(g["model_side"].isna(), np.nan, (g["model_side"] == g["winner"]).astype(float))
    for col, p in (("ll_model", g["p_model"]), ("ll_market", g["market_home"]), ("ll_blend", g["p_blend"])):
        pp = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
        g[col] = -(g["home_win"] * np.log(pp) + (1 - g["home_win"]) * np.log(1 - pp))
    g["total"] = g["home_score"] + g["away_score"]
    line = g["ou_line"].astype(float)
    g["total_result"] = np.select([line.isna(), g["total"] > line, g["total"] < line], [None, "over", "under"], "push")
    lean = g["p_over_model"] - g["p_over_market"]
    g["model_total_lean"] = np.where(lean.isna() | (lean == 0), None, np.where(lean > 0, "over", "under"))
    ok = g["model_total_lean"].notna() & g["total_result"].isin(["over", "under"])
    g["model_total_lean_right"] = np.where(ok, (g["model_total_lean"] == g["total_result"]).astype(float), np.nan)
    return g


def summarize(g: pd.DataFrame) -> dict:
    if g is None or g.empty:
        return {"games": 0}
    mk = g.dropna(subset=["market_home"])
    side = g["model_side_won"].dropna()
    lean = g["model_total_lean_right"].dropna()
    up = g.sort_values("p_winner_blend").iloc[0]
    return {
        "games": int(len(g)), "sources": sorted(g["source"].dropna().unique().tolist()),
        "favourites_won": int(g["favourite_won"].sum()),
        "with_market": int(len(mk)),
        "ll_model": float(mk["ll_model"].mean()) if len(mk) else np.nan,
        "ll_market": float(mk["ll_market"].mean()) if len(mk) else np.nan,
        "ll_blend": float(mk["ll_blend"].mean()) if len(mk) else np.nan,
        "model_side_games": int(len(side)), "model_side_won": int(side.sum()),
        "overs": int((g["total_result"] == "over").sum()), "unders": int((g["total_result"] == "under").sum()),
        "total_lean_games": int(len(lean)), "total_lean_right": int(lean.sum()),
        "biggest_upset": {"winner": up["winner"], "matchup": f"{up['away_team']} @ {up['home_team']}",
                          "p_winner": float(up["p_winner_blend"])},
    }


def _pct(x):
    return f"{100 * x:.0f}%" if pd.notna(x) else "n/a"


def game_line(r) -> str:
    """One sentence for a game card, e.g. 'Pre-game: TOR 58% (market 56%, model 63%); TOR won as the favourite.'"""
    fav_p = r["p_blend"] if r["favourite"] == r["home_team"] else 1 - r["p_blend"]
    mk = r["market_home"] if r["favourite"] == r["home_team"] else 1 - r["market_home"]
    md = r["p_model"] if r["favourite"] == r["home_team"] else 1 - r["p_model"]
    s = f"Pre-game: {r['favourite']} {_pct(fav_p)}"
    s += f" (market {_pct(mk)}, model {_pct(md)})" if pd.notna(r["market_home"]) else f" (model only, no line)"
    if fav_p < COIN_FLIP:
        s += f", close to a coin flip; {r['winner']} won."
    else:
        s += f"; {r['winner']} won" + (" as the favourite." if r["favourite_won"] else
                                       f", an upset at {_pct(r['p_winner_blend'])}.")
    if r.get("total_result") in ("over", "under", "push"):
        s += f" Total {int(r['total'])} vs line {r['ou_line']:g}: {r['total_result']}"
        s += (f" (model leaned {r['model_total_lean']})." if r.get("model_total_lean") else ".")
    return s


def slate_facts(summary: dict, g: pd.DataFrame, day: str) -> str:
    """Plain-text evidence for an LLM explainer. Every number an explanation may use is here."""
    if not summary.get("games"):
        return f"Slate {day}: no graded games."
    s = summary
    src = "live pre-game runs" if s["sources"] == ["live"] else (
        "walk-forward backtest predictions" if s["sources"] == ["backtest"] else "live runs and backtest predictions")
    lines = [f"Slate {day}: {s['games']} games graded against {src}.",
             f"Pre-game favourites (blend) won {s['favourites_won']} of {s['games']}; "
             f"underdogs won {s['games'] - s['favourites_won']}.",
             f"Teams the model and market favoured: {s['favourites_won']} won, "
             f"{s['games'] - s['favourites_won']} lost."]
    fav_p = np.where(g["p_blend"] >= 0.5, g["p_blend"], 1 - g["p_blend"])
    flips = int((fav_p < COIN_FLIP).sum())
    if flips:
        lines.append(f"{flips} of the {s['games']} games were close to coin flips (favourite under "
                     f"{100 * COIN_FLIP:.0f}%).")
    if s["with_market"] < s["games"]:
        lines.append(f"{s['games'] - s['with_market']} games had no stored pre-game line, so they use the model only.")
    if s["with_market"]:
        lines.append(f"Log loss on {s['with_market']} games with a line: model {s['ll_model']:.3f}, market "
                     f"{s['ll_market']:.3f}, blend {s['ll_blend']:.3f} (lower is better).")
    if s["model_side_games"]:
        lines.append(f"Where the model disagreed with the market, its side won {s['model_side_won']} of "
                     f"{s['model_side_games']}.")
    if s["total_lean_games"]:
        lines.append(f"Totals: {s['overs']} overs, {s['unders']} unders; the model's over/under lean was right "
                     f"{s['total_lean_right']} of {s['total_lean_games']}.")
    u = s["biggest_upset"]
    lines.append(f"Biggest upset: {u['winner']} won {u['matchup']} at a pre-game {_pct(u['p_winner'])}.")
    for _, r in g.iterrows():
        lines.append(f"{r['away_team']} @ {r['home_team']}: " + game_line(r))
    return "\n".join(lines)


def slate_prose(summary: dict, day: str = "", log_loss: bool = True) -> str:
    """Two or three plain sentences written by code: the always-correct default review of a slate.
    log_loss=False leaves out the model-vs-market comparison (the version handed to the LLM to reword,
    since a one-night "better than the market" invites a verdict)."""
    s = summary
    if not s.get("games"):
        return ""
    dogs = s["games"] - s["favourites_won"]
    out = [f"Of {s['games']} graded games, the pre-game favourite won {s['favourites_won']} and the "
           f"underdog won {dogs}."]
    u = s["biggest_upset"]
    out.append(f"The biggest upset was {u['winner']} in {u['matchup']}, given a {100 * u['p_winner']:.0f}% chance "
               "before the game.")
    if not s["with_market"]:
        out.append("No pre-game betting lines are stored for these games, so this is the model alone.")
    elif log_loss:
        if s["ll_blend"] < s["ll_market"]:
            better = "lower (better) than"
        elif s["ll_blend"] > s["ll_market"]:
            better = "higher (worse) than"
        else:
            better = "equal to"
        out.append(f"On the {s['with_market']} games with a line, the blend's log loss ({s['ll_blend']:.3f}) was "
                   f"{better} the market's ({s['ll_market']:.3f}); one night says little about either.")
    return " ".join(out)
