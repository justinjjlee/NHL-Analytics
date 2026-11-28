"""Predict an NHL slate (default: tomorrow) using the project pipeline.

Fetches the schedule from --start-date through the target date, builds leak-free pre-game
features for *every* game (unplayed games get features from the latest state without
updating it), trains on completed games before the target day, and writes predictions for
games whose local (US/Eastern) date is the target date.

Previously: unplayed games had no features at all (every game got the same probability),
and the target filter was `game_date == midnight UTC`, so only games starting exactly at
00:00 UTC were ever predicted.

Usage:
  python scripts/predict_tomorrow.py --date 2025-12-15 --start-date 2023-10-01 --out outputs/pred.csv
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import fetch_schedule  # noqa: E402
from src.features import FEATURES, build_features  # noqa: E402
from src.game_stats import STAT_FEATURES, add_shot_goalie_features, load_player_box  # noqa: E402
from src.models import MoneylineModel, RegModel, TotalsModel  # noqa: E402

LOCAL_TZ = "America/New_York"  # NHL schedules by Eastern date
BOX_DIR = Path(__file__).resolve().parents[4] / "latest" / "box"
MODEL_FEATURES = FEATURES + STAT_FEATURES


def load_starters(path):
    """CSV with game_pk,home_goalie_id,away_goalie_id for confirmed starters."""
    if not path:
        return None
    s = pd.read_csv(path)
    return {int(r.game_pk): (int(r.home_goalie_id), int(r.away_goalie_id)) for r in s.itertuples()}


def predict_slate(df: pd.DataFrame, target_day: pd.Timestamp, players: pd.DataFrame = None, starters=None) -> pd.DataFrame:
    """df: schedule rows (played and unplayed). Returns predictions for target_day's games."""
    df = df.drop_duplicates("game_pk").copy()
    df["game_date"] = pd.to_datetime(df["game_date"], utc=True)
    df = build_features(df)
    players = load_player_box(BOX_DIR) if players is None else players
    df = add_shot_goalie_features(df, players, starters)

    local_day = df["game_date"].dt.tz_convert(LOCAL_TZ).dt.normalize().dt.tz_localize(None)
    is_target = local_day == target_day.normalize()
    played = df["home_score"].notna() & df["away_score"].notna()
    train = df[played & (local_day < target_day.normalize())]
    slate = df[is_target].copy()
    if slate.empty:
        return slate
    if len(train) < 200:
        raise RuntimeError(f"Only {len(train)} completed games before {target_day.date()} - not enough to train")

    y_win = (train["home_score"] > train["away_score"]).astype(int)
    ml = MoneylineModel().fit(train[MODEL_FEATURES], y_win)
    tot = TotalsModel().fit(train[MODEL_FEATURES], train["home_score"] + train["away_score"])
    sp = RegModel().fit(train[MODEL_FEATURES], train["home_score"] - train["away_score"])

    slate["pred_home_win_prob"] = ml.predict_proba(slate[MODEL_FEATURES])[:, 1]
    slate["pred_total_goals"] = tot.predict(slate[MODEL_FEATURES])
    slate["pred_goal_diff"] = sp.predict(slate[MODEL_FEATURES])
    slate["already_final"] = played[is_target].to_numpy()
    slate["n_train_games"] = len(train)
    return slate


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (Eastern). Default: tomorrow")
    parser.add_argument("--start-date", type=str, default="2023-10-01", help="Start of history to fetch")
    parser.add_argument("--starters", type=str, default=None,
                        help="CSV game_pk,home_goalie_id,away_goalie_id of confirmed starters (else projected)")
    parser.add_argument("--out", type=str, default="outputs/predictions_tomorrow.csv")
    args = parser.parse_args(argv)

    today_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).normalize()
    target_day = pd.Timestamp(args.date) if args.date else today_local + pd.Timedelta(days=1)
    # +1 day: late Eastern games start after midnight UTC
    fetch_end = (target_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Fetching schedule {args.start_date} -> {fetch_end} (predicting {target_day.date()})")
    df = fetch_schedule(args.start_date, fetch_end)
    if df is None or df.empty:
        print("No games returned from schedule APIs.")
        sys.exit(1)

    slate = predict_slate(df, target_day, starters=load_starters(args.starters))
    if slate.empty:
        print(f"No games scheduled for {target_day.date()}.")
        sys.exit(0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    slate.to_csv(args.out, index=False)
    show = slate[["game_pk", "away_team", "home_team", "pred_home_win_prob", "pred_total_goals",
                  "goalie_id_home", "goalie_id_away", "goalie_known_home", "already_final"]]
    print(show.round(3).to_string(index=False))
    print(f"Wrote {args.out} ({len(slate)} games, trained on {slate['n_train_games'].iloc[0]})")


if __name__ == "__main__":
    main()
