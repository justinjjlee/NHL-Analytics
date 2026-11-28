"""Score logged predictions against the closing line (closing-line value, CLV).

Accuracy over a few hundred games is mostly noise. A faster and more reliable sign of real edge is
whether the line moves TOWARD the model after it predicts: if the model says 58% when the market says
52% and the market closes at 55%, the model knew something early. If it closes at 51%, the gap was noise.

Inputs
  outputs/prediction_log.csv      appended by predict_tomorrow.py (prediction + market price at run time)
  latest/box/<season>_odds_US.csv  latest pre-game snapshot per game = closing line (as close as the
                                   scheduled pulls get; see lead_hours)
  latest/box/<season>_box.csv      results

Usage (from the repo root):
  python packages/nhl_model/nhl_model/scripts/clv_report.py [--min-gap 0.04] [--since 2026-11-01]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_box_games  # noqa: E402
from src.evaluate import score  # noqa: E402
from src.market import load_market  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
BOX = REPO / "latest" / "box"


def build(log_path, since=None) -> pd.DataFrame:
    log = pd.read_csv(log_path)
    log["run_utc"] = pd.to_datetime(log["run_utc"], utc=True)
    log["game_date"] = pd.to_datetime(log["game_date"], utc=True)
    log = log[log["run_utc"] < log["game_date"]]  # only predictions made before puck drop
    if since:
        log = log[log["game_date"] >= pd.Timestamp(since, tz="UTC")]
    log = log.sort_values("run_utc").drop_duplicates("game_pk", keep="last")  # last pre-game run per game
    close = load_market(BOX, "US")[["game_pk", "p_market", "lead_hours", "odds_updated_utc"]].rename(
        columns={"p_market": "close_home", "lead_hours": "close_lead_hours", "odds_updated_utc": "close_updated_utc"})
    games = load_box_games(BOX)[["game_pk", "home_score", "away_score"]]
    d = log.merge(close, on="game_pk", how="left").merge(games, on="game_pk", how="left")
    d["home_win"] = np.where(d["home_score"].notna(), (d["home_score"] > d["away_score"]).astype(float), np.nan)
    # the close only counts if it was captured after the prediction's market snapshot
    upd_run = pd.to_datetime(d["odds_updated_utc"], utc=True, errors="coerce")
    upd_close = pd.to_datetime(d["close_updated_utc"], utc=True, errors="coerce")
    d.loc[upd_close < upd_run, "close_home"] = np.nan
    return d


def report(d: pd.DataFrame, min_gap: float) -> None:
    n_all = len(d)
    d = d.dropna(subset=["market_home"])
    print(f"Logged games with a pre-game prediction: {n_all}; with the market price at run time: {len(d)}")
    c = d.dropna(subset=["close_home"])
    if len(c):
        gap = c["pred_home_win_prob"] - c["market_home"]
        move = c["close_home"] - c["market_home"]
        print(f"\n== Line movement after the prediction (n={len(c)}, close captured a median "
              f"{c['close_lead_hours'].median():.1f} h before puck drop) ==")
        print(f"corr(model - market at run, close - market at run) = {np.corrcoef(gap, move)[0, 1]:+.3f}" if len(c) > 2 else "")
        picks = c[gap.abs() >= min_gap].copy()
        if len(picks):
            side = np.sign(picks["pred_home_win_prob"] - picks["market_home"])
            picks["clv"] = side * (picks["close_home"] - picks["market_home"])
            se = picks["clv"].std(ddof=1) / np.sqrt(len(picks)) if len(picks) > 1 else np.nan
            print(f"Games where |model - market| >= {min_gap:.0%}: {len(picks)}; mean CLV on the model's side "
                  f"{100 * picks['clv'].mean():+.2f} pts (SE {100 * se:.2f}); line moved toward model in "
                  f"{(picks['clv'] > 0).mean():.0%}")
            print("  CLV > 0 consistently (2+ SE over a few hundred games) would be real evidence of edge.")
    r = d.dropna(subset=["home_win"])
    if len(r):
        print(f"\n== Results (n={len(r)}) — log loss, lower is better; noisy below ~1,000 games ==")
        out = {"model": score(r["home_win"], r["pred_home_win_prob"])["logloss"],
               "market at run time": score(r["home_win"], r["market_home"])["logloss"]}
        if r["pred_home_win_prob_blend"].notna().all():
            out["blend"] = score(r["home_win"], r["pred_home_win_prob_blend"])["logloss"]
        rc = r.dropna(subset=["close_home"])
        if len(rc):
            out[f"closing line (n={len(rc)})"] = score(rc["home_win"], rc["close_home"])["logloss"]
        for k, v in out.items():
            print(f"  {k:28s} {v:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(REPO / "outputs" / "prediction_log.csv"))
    ap.add_argument("--min-gap", type=float, default=0.04)
    ap.add_argument("--since", default=None)
    a = ap.parse_args(argv)
    if not Path(a.log).exists():
        print(f"No prediction log at {a.log}. Run predict_tomorrow.py (it appends there) and come back after games close.")
        return
    report(build(a.log, a.since), a.min_gap)


if __name__ == "__main__":
    main()
