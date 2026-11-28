"""Evaluation helpers: probabilistic scores, calibration, market comparison, real-odds betting."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds > 0, 1 + odds / 100.0, 1 + 100.0 / -odds)


def devig_two_way(dec_home, dec_away):
    """Proportional de-vig of a two-way market -> (p_home, overround)."""
    ih, ia = 1 / np.asarray(dec_home, float), 1 / np.asarray(dec_away, float)
    return ih / (ih + ia), ih + ia


def score(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, int)
    return {"n": len(y), "logloss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
            "acc": float(((p > 0.5) == y).mean())}


def calibration_table(y, p, bins=(0, .35, .4, .45, .5, .55, .6, .65, 1)) -> pd.DataFrame:
    d = pd.DataFrame({"p": p, "y": y})
    d["bin"] = pd.cut(d["p"], bins)
    return d.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))


def backtest_by_month(predictions_df: pd.DataFrame):
    df = predictions_df.copy()
    df["month"] = pd.to_datetime(df["game_date"]).dt.to_period("M")
    return df.groupby("month").agg({"pred_home_win_prob": "mean", "home_win": "mean"})


def simulate_bets(df: pd.DataFrame, min_edge: float = 0.02, prob_col: str = "pred_home_win_prob",
                  dec_home_col: str = "dec_home", dec_away_col: str = "dec_away") -> dict:
    """Flat 1-unit bets on whichever side has expected value > min_edge, at the real price.

    The previous version assumed a 1.90 payout on every home bet, which overstated
    profit by ~100u in 2024-25 because favourites actually paid ~1.64.
    Requires decimal odds columns; returns summary dict.
    """
    p = df[prob_col].to_numpy(float)
    dh, da = df[dec_home_col].to_numpy(float), df[dec_away_col].to_numpy(float)
    y = df["home_win"].to_numpy(int)
    ev_h, ev_a = p * dh - 1, (1 - p) * da - 1
    bet_h = (ev_h > min_edge) & (ev_h >= ev_a)
    bet_a = (ev_a > min_edge) & (ev_a > ev_h)
    pnl = np.where(bet_h, np.where(y == 1, dh - 1, -1.0), 0.0) + np.where(bet_a, np.where(y == 0, da - 1, -1.0), 0.0)
    n = int(bet_h.sum() + bet_a.sum())
    return {"bets": n, "units": float(pnl.sum()), "roi": float(pnl.sum() / n) if n else 0.0}
