"""Predict tomorrow's NHL slate using the project pipeline.

Fetches schedule from a configurable start date up to the given date (default: tomorrow),
creates features, trains models on historical games (everything before target date),
and writes a CSV with predictions for games on the target date.

Usage:
  python scripts\predict_tomorrow.py --date 2025-12-15 --start-date 2019-10-01 --out outputs/pred_tom.csv
"""
import argparse
from datetime import datetime, timedelta
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# ensure package import
try:
    from src.data import fetch_schedule
    from src.features import compute_elo, rolling_team_stats, add_goalie_features
    from src.models import MoneylineModel, RegModel
except Exception as e:
    print("Error importing package modules:", e)
    raise

import pandas as pd


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None, help="Target date for predictions (YYYY-MM-DD). Default: tomorrow")
    parser.add_argument("--start-date", type=str, default="2019-10-01", help="Start date to fetch historical schedule")
    parser.add_argument("--with-goalie", action="store_true", help="Attempt to add goalie features (may be placeholders)")
    parser.add_argument("--out", type=str, default="outputs/predictions_tomorrow.csv", help="Output CSV path")
    args = parser.parse_args(argv)

    target_date = pd.to_datetime(args.date) if args.date else (pd.Timestamp.utcnow().normalize() + pd.Timedelta(days=1))
    # ensure timezone-aware comparisons: convert to UTC
    if target_date.tzinfo is None:
        target_date = target_date.tz_localize("UTC")
    start_date = pd.to_datetime(args.start_date)
    end_date = target_date

    print(f"Fetching schedule from {start_date.date()} to {end_date.date()} (target predictions for {target_date.date()})")

    try:
        df = fetch_schedule(start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
    except Exception as e:
        print("Failed to fetch schedule from NHL API:", e)
        print("Cannot continue without schedule data. If you want to generate synthetic or manual predictions, run the script with a local schedule file.")
        sys.exit(2)

    if df.empty:
        print("No games returned from schedule API in the requested window.")
        sys.exit(1)

    # Separate historical (completed) and future games early
    df["game_date"] = pd.to_datetime(df["game_date"])
    if df["game_date"].dt.tz is None:
        df["game_date"] = df["game_date"].dt.tz_localize("UTC")
    
    # Historical games have scores; future games don't
    df_historical = df[df["home_score"].notna() & df["away_score"].notna()].copy()
    df_future = df[df["home_score"].isna() | df["away_score"].isna()].copy()
    
    # compute derived fields only on historical data
    df_historical = compute_elo(df_historical)
    df_historical = rolling_team_stats(df_historical)
    if args.with_goalie:
        print("Adding goalie features (may be placeholders)")
        df_historical = add_goalie_features(df_historical)

    # Combine back
    df = pd.concat([df_historical, df_future], ignore_index=True)

    # training data = everything strictly before target_date
    train_df = df[df["game_date"] < target_date]
    test_df = df[df["game_date"] == target_date]

    if test_df.empty:
        print(f"No games scheduled for {target_date.date()}. Nothing to predict.")
        sys.exit(0)

    features = ["elo_diff", "gf_roll_home", "ga_roll_home", "win_pct_roll_home",
                "gf_roll_away", "ga_roll_away", "win_pct_roll_away", "rest_days_home", "rest_days_away",
                "gf_season_avg_home", "ga_season_avg_home", "gf_season_avg_away", "ga_season_avg_away"]

    # drop rows missing the core features in training
    train_df = train_df.dropna(subset=["gf_roll_home", "gf_roll_away", "elo_diff"]) 

    if train_df.empty:
        print("Not enough historical data to train models (missing features). Aborting.")
        sys.exit(3)

    X_train = train_df[features].fillna(0)
    y_money = (train_df["home_score"] > train_df["away_score"]).astype(int)
    y_total = train_df["home_score"] + train_df["away_score"]
    y_spread = train_df["home_score"] - train_df["away_score"]

    # fit models
    print("Training models on historical data (this may take a moment)")
    ml = MoneylineModel(); ml.fit(X_train, y_money)
    tot = RegModel(); tot.fit(X_train, y_total)
    sp = RegModel(); sp.fit(X_train, y_spread)

    # prepare test features for target date (fillna with zeros)
    X_test = test_df[features].fillna(0)

    test_df = test_df.copy()
    if hasattr(ml, "predict_proba"):
        test_df["pred_home_win_prob"] = ml.predict_proba(X_test)[:, 1]
    else:
        test_df["pred_home_win_prob"] = None
    test_df["pred_total_goals"] = tot.predict(X_test)
    test_df["pred_goal_diff"] = sp.predict(X_test)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    test_df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(test_df)} games)")

if __name__ == "__main__":
    main()
