"""Predict an NHL slate (default: tomorrow) using the project pipeline.

Fetches the schedule from --start-date through the target date, builds leak-free pre-game
features for *every* game (unplayed games get features from the latest state without
updating it), trains on completed games before the target day, and writes predictions for
games whose local (US/Eastern) date is the target date.

Previously: unplayed games had no features at all (every game got the same probability),
and the target filter was `game_date == midnight UTC`, so only games starting exactly at
00:00 UTC were ever predicted.

History: completed games come from latest/box (2013 onward, the same data the backtest uses); the
NHL API schedule covers the recent window (--start-date, default 45 days before the target) and the
unplayed games. Previously only API games since 2023-10-01 were used, so the live model differed
from the backtested one.

Market: the current DraftKings pre-game line is fetched from the NHL partner feed at run time and
stored with the prediction (market_home, ou_line, ...), plus a market-anchored blend
(pred_home_win_prob_blend) using the weight the backtest fitted (model_card.json). Every run is
appended to outputs/prediction_log.csv so scripts/clv_report.py can score it against the closing line.

Usage:
  python scripts/predict_tomorrow.py --date 2025-12-15 --out outputs/pred.csv
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import combine_history, fetch_schedule, load_box_games  # noqa: E402
from src.market import fetch_live_market  # noqa: E402
from src.features import FEATURES, TOTALS_EXTRA, build_features  # noqa: E402
from src.game_stats import STAT_FEATURES, add_shot_goalie_features, load_player_box  # noqa: E402
from src.models import MoneylineModel, OverModel, RegModel, TotalsModel  # noqa: E402
from src.starters import fetch_probables, goalie_directory, resolve_starters  # noqa: E402

LOCAL_TZ = "America/New_York"  # NHL schedules by Eastern date
BOX_DIR = Path(__file__).resolve().parents[4] / "latest" / "box"
MODEL_FEATURES = FEATURES + STAT_FEATURES
TOTALS_FEATURES = MODEL_FEATURES + TOTALS_EXTRA
OVER_LINES = (4.5, 5.5, 6.5, 7.5)
CARD = Path(__file__).resolve().parents[1] / "model_card.json"
LOG_COLS = ["run_utc", "game_pk", "game_date", "away_team", "home_team", "pred_home_win_prob",
            "pred_home_win_prob_blend", "market_home", "dk_home", "dk_away", "odds_updated_utc",
            "pred_total_goals", "ou_line", "p_over_model", "p_over_market",
            "goalie_name_home", "goalie_source_home", "goalie_name_away", "goalie_source_away", "already_final"]


def blend_weight() -> float:
    """Weight on the model in the logit blend with the market, as fitted by backtest.py."""
    try:
        return float(json.loads(CARD.read_text())["blend_weight_model"])
    except Exception:
        return 0.1


def add_market(slate: pd.DataFrame) -> pd.DataFrame:
    """Attach the live pre-game line and the market-anchored blend. Never fails the run."""
    try:
        mk = fetch_live_market("US")
    except Exception as exc:
        print(f"WARNING: could not fetch live odds ({exc}); market columns left empty")
        mk = pd.DataFrame(columns=["game_pk"])
    mk = mk.rename(columns={"p_market": "market_home", "home_odds_value": "dk_home", "away_odds_value": "dk_away"})
    keep = [c for c in ("game_pk", "market_home", "dk_home", "dk_away", "odds_updated_utc", "ou_line",
                        "p_over_market", "over_odds", "under_odds", "puck_line_home") if c in mk]
    slate = slate.merge(mk[keep], on="game_pk", how="left")
    for c in ("market_home", "dk_home", "dk_away", "odds_updated_utc", "ou_line", "p_over_market"):
        if c not in slate:
            slate[c] = np.nan
    w = blend_weight()
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    b = 1 / (1 + np.exp(-((1 - w) * lg(slate["market_home"].astype(float)) + w * lg(slate["pred_home_win_prob"]))))
    slate["pred_home_win_prob_blend"] = np.where(slate["market_home"].notna(), b, np.nan)
    slate["blend_weight_model"] = w
    by_line = {L: slate[f"p_over_{L}"] for L in OVER_LINES if f"p_over_{L}" in slate}
    slate["p_over_model"] = [by_line[l].iloc[i] if l in by_line else np.nan
                             for i, l in enumerate(slate["ou_line"].to_numpy())]
    return slate


def append_log(slate: pd.DataFrame, path) -> None:
    """One row per game per run, so predictions can later be scored against the closing line."""
    log = slate.assign(run_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    log = log.reindex(columns=LOG_COLS)
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != LOG_COLS:  # columns changed since the log was started: rewrite it with the new header
            old = pd.read_csv(path)
            pd.concat([old.reindex(columns=LOG_COLS), log], ignore_index=True).to_csv(path, index=False)
            return
    log.to_csv(path, mode="a", header=not path.exists(), index=False)


def freeze_started(slate: pd.DataFrame, out_path) -> tuple:
    """Re-runs during the slate (scripts/goalie_watch.py) must not overwrite games that already started:
    the live odds feed drops them and their starters no longer matter. Keep the previous file's row for
    those games (updating only already_final). Returns (slate, frozen game_pks)."""
    p = Path(out_path)
    if not p.exists():
        return slate, set()
    prev = pd.read_csv(p)
    started = pd.to_datetime(slate["game_date"], utc=True) <= pd.Timestamp.now(tz="UTC")
    keep = prev[prev["game_pk"].isin(slate.loc[started, "game_pk"])].copy()
    if keep.empty:
        return slate, set()
    keep["game_date"] = pd.to_datetime(keep["game_date"], utc=True)
    keep["already_final"] = keep["game_pk"].map(slate.set_index("game_pk")["already_final"])
    out = pd.concat([slate[~slate["game_pk"].isin(keep["game_pk"])], keep.reindex(columns=slate.columns)])
    return out.sort_values(["game_date", "game_pk"]).reset_index(drop=True), set(keep["game_pk"])


def load_starters(path):
    """CSV with game_pk,home_goalie_id,away_goalie_id for confirmed starters."""
    if not path:
        return None
    s = pd.read_csv(path)
    return {int(r.game_pk): (int(r.home_goalie_id), int(r.away_goalie_id)) for r in s.itertuples()}


def auto_starters(df: pd.DataFrame, target_day: pd.Timestamp, players: pd.DataFrame):
    """Daily Faceoff + ESPN probable/confirmed starters for target_day's games, mapped to NHL playerIds."""
    d = df.drop_duplicates("game_pk").copy()
    d["game_date"] = pd.to_datetime(d["game_date"], utc=True)
    local_day = d["game_date"].dt.tz_convert(LOCAL_TZ).dt.normalize().dt.tz_localize(None)
    slate = d[local_day == target_day.normalize()]
    if slate.empty:
        return {}, pd.DataFrame()
    try:
        probables = fetch_probables(target_day)
    except Exception as exc:
        print(f"WARNING: could not fetch probable goalies ({exc}); starters will be projected")
        return {}, pd.DataFrame()
    return resolve_starters(slate, probables, goalie_directory(players))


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
    total = train["home_score"] + train["away_score"]
    tot = TotalsModel().fit(train[TOTALS_FEATURES], total)
    over = OverModel(OVER_LINES).fit(train[TOTALS_FEATURES], total)
    sp = RegModel().fit(train[MODEL_FEATURES], train["home_score"] - train["away_score"])

    slate["pred_home_win_prob"] = ml.predict_proba(slate[MODEL_FEATURES])[:, 1]
    slate["pred_total_goals"] = tot.predict(slate[TOTALS_FEATURES])
    for L in OVER_LINES:
        slate[f"p_over_{L}"] = over.predict_over(slate[TOTALS_FEATURES], L)
    slate["pred_goal_diff"] = sp.predict(slate[MODEL_FEATURES])
    slate["already_final"] = played[is_target].to_numpy()
    slate["n_train_games"] = len(train)
    return slate


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (Eastern). Default: tomorrow")
    parser.add_argument("--start-date", type=str, default=None,
                        help="Start of the NHL API schedule window (default: 45 days before --date). "
                             "Older games come from latest/box")
    parser.add_argument("--history-from", type=int, default=2013, help="First season of latest/box history")
    parser.add_argument("--no-market", action="store_true", help="skip the live odds fetch")
    parser.add_argument("--log", type=str, default=str(Path(__file__).resolve().parents[4] / "outputs" / "prediction_log.csv"),
                        help="append every prediction here ('' to disable)")
    parser.add_argument("--starters", type=str, default="auto",
                        help="'auto' (default): Daily Faceoff + ESPN starters; 'none': project from recent "
                             "usage; or a CSV game_pk,home_goalie_id,away_goalie_id (takes precedence over ESPN)")
    parser.add_argument("--out", type=str, default="outputs/predictions_tomorrow.csv")
    args = parser.parse_args(argv)

    today_local = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).normalize()
    target_day = pd.Timestamp(args.date) if args.date else today_local + pd.Timedelta(days=1)
    # +1 day: late Eastern games start after midnight UTC
    fetch_end = (target_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    start = args.start_date or (target_day - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    print(f"Fetching schedule {start} -> {fetch_end} (predicting {target_day.date()})")
    api = fetch_schedule(start, fetch_end)
    if api is None or api.empty:
        print("No games returned from schedule APIs.")
        sys.exit(1)
    hist = load_box_games(BOX_DIR, first=args.history_from)
    hist = hist[hist["game_date"] < pd.Timestamp(start, tz="UTC")]
    df = combine_history(hist, api)
    print(f"History: {len(hist):,} box-score games since {args.history_from} + {len(api):,} API games")

    players = load_player_box(BOX_DIR)
    starters, info = {}, pd.DataFrame()
    if args.starters != "none":
        starters, info = auto_starters(df, target_day, players)
    if args.starters not in ("auto", "none"):
        starters.update(load_starters(args.starters))  # manual CSV wins
    slate = predict_slate(df, target_day, players=players, starters=starters or None)
    if slate.empty:
        print(f"No games scheduled for {target_day.date()}.")
        sys.exit(0)

    for side in ("home", "away"):
        src = info[info["side"] == side].set_index("game_pk") if len(info) else pd.DataFrame(columns=["goalie_name", "status"])
        slate[f"goalie_name_{side}"] = slate["game_pk"].map(src["goalie_name"]) if len(src) else None
        status = slate["game_pk"].map(src["status"]) if len(src) else pd.Series(None, index=slate.index)
        slate[f"goalie_source_{side}"] = status.where(slate[f"goalie_known_{side}"] == 1, "projected").fillna("manual")
        for col in ("provider", "updated", "other_name"):
            slate[f"goalie_{col}_{side}"] = slate["game_pk"].map(src[col]) if len(src) and col in src else None
    if not args.no_market:
        slate = add_market(slate)
    slate, frozen = freeze_started(slate, args.out)
    if frozen:
        print(f"Kept the earlier pre-game rows for {len(frozen)} game(s) already under way")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    slate.to_csv(args.out, index=False)
    if args.log:
        append_log(slate[~slate["game_pk"].isin(frozen)], args.log)
    show = slate[[c for c in ["game_pk", "away_team", "home_team", "pred_home_win_prob", "market_home",
                              "pred_home_win_prob_blend", "pred_total_goals", "ou_line",
                  "goalie_name_home", "goalie_source_home", "goalie_name_away", "goalie_source_away", "already_final"]
                 if c in slate]]
    print(show.round(3).to_string(index=False))
    print(f"Wrote {args.out} ({len(slate)} games, trained on {slate['n_train_games'].iloc[0]})")


if __name__ == "__main__":
    main()
