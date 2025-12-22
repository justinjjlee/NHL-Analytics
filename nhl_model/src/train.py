import argparse
from datetime import date
import pandas as pd
from .data import fetch_schedule
from .features import compute_elo, rolling_team_stats
from .features import add_goalie_features
from .models import MoneylineModel, RegModel, eval_moneyline, eval_reg
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
import os


def prepare_dataset(start_season: int, end_season: int):
    frames = []
    for y in range(start_season, end_season + 1):
        start = f"{y}-10-01"
        end = f"{y+1}-04-30"
        print(f"Fetching {start} to {end}")
        df = fetch_schedule(start, end)
        frames.append(df)
    all_games = pd.concat(frames, ignore_index=True)
    all_games["total_goals"] = all_games["home_score"] + all_games["away_score"]
    all_games["home_win"] = (all_games["home_score"] > all_games["away_score"]).astype(int)
    all_games["goal_diff"] = all_games["home_score"] - all_games["away_score"]
    return all_games


def build_and_train(args):
    df = prepare_dataset(args.start_season, args.end_season)
    df = compute_elo(df)
    df = rolling_team_stats(df)
    if args.with_goalie:
        print("Adding goalie features (this may hit the network on first run; results cached)")
        df = add_goalie_features(df, window=args.goalie_window)

    df = df.dropna(subset=["gf_roll_home", "gf_roll_away", "elo_diff"])

    X = df[["elo_diff", "gf_roll_home", "ga_roll_home", "win_pct_roll_home",
            "gf_roll_away", "ga_roll_away", "win_pct_roll_away", "rest_days_home", "rest_days_away",
            "gf_season_avg_home", "ga_season_avg_home", "gf_season_avg_away", "ga_season_avg_away"]]
    X = X.fillna(0)

    y_money = df["home_win"]
    y_total = df["total_goals"]
    y_spread = df["goal_diff"]

    df["game_date"] = pd.to_datetime(df["game_date"])
    split_date = df["game_date"].max() - pd.DateOffset(months=6)

    train_idx = df["game_date"] < split_date
    test_idx = ~train_idx

    X_train, X_test = X[train_idx], X[test_idx]
    y_m_train, y_m_test = y_money[train_idx], y_money[test_idx]
    y_t_train, y_t_test = y_total[train_idx], y_total[test_idx]
    y_s_train, y_s_test = y_spread[train_idx], y_spread[test_idx]

    ml = MoneylineModel()
    if args.tune:
        print("Tuning Moneyline model")
        param_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
        g = GridSearchCV(ml.pipe, param_grid, cv=3, scoring="neg_log_loss", n_jobs=1)
        g.fit(X_train, y_m_train)
        ml.pipe = g.best_estimator_
        print("Best params:", g.best_params_)
    else:
        ml.fit(X_train, y_m_train)
    m_eval = eval_moneyline(ml, X_test, y_m_test)
    print("Moneyline eval:", m_eval)

    tot = RegModel()
    if args.tune:
        print("Tuning Total Goals model")
        param_grid = {"reg__max_iter": [100, 200], "reg__learning_rate": [0.05, 0.1]}
        g = GridSearchCV(tot.pipe, param_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=1)
        g.fit(X_train, y_t_train)
        tot.pipe = g.best_estimator_
        print("Best params:", g.best_params_)
    else:
        tot.fit(X_train, y_t_train)
    t_eval = eval_reg(tot, X_test, y_t_test)
    print("Totals eval:", t_eval)

    sp = RegModel()
    if args.tune:
        print("Tuning Spread model")
        param_grid = {"reg__max_iter": [100, 200], "reg__learning_rate": [0.05, 0.1]}
        g = GridSearchCV(sp.pipe, param_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=1)
        g.fit(X_train, y_s_train)
        sp.pipe = g.best_estimator_
        print("Best params:", g.best_params_)
    else:
        sp.fit(X_train, y_s_train)
    s_eval = eval_reg(sp, X_test, y_s_test)
    print("Spread eval:", s_eval)

    os.makedirs(args.out, exist_ok=True)
    ml.save(os.path.join(args.out, "model_moneyline.joblib"))
    tot.save(os.path.join(args.out, "model_total.joblib"))
    sp.save(os.path.join(args.out, "model_spread.joblib"))

    sample = df[test_idx].copy()
    sample_features = X_test
    sample["pred_home_win_prob"] = ml.predict_proba(sample_features)[:, 1]
    sample["pred_total_goals"] = tot.predict(sample_features)
    sample["pred_goal_diff"] = sp.predict(sample_features)
    out_pred_path = getattr(args, "save_predictions", None) or os.path.join(args.out, "predictions_test.csv")
    os.makedirs(os.path.dirname(out_pred_path), exist_ok=True)
    sample.to_csv(out_pred_path, index=False)
    print("Saved models and test predictions to", out_pred_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-season", type=int, default=2019)
    parser.add_argument("--end-season", type=int, default=2023)
    parser.add_argument("--out", type=str, default="models")
    parser.add_argument("--tune", action="store_true", help="Run basic hyperparameter tuning")
    parser.add_argument("--with-goalie", action="store_true", help="Enrich dataset with goalie season stats and starting goalie ids")
    parser.add_argument("--goalie-window", type=int, default=5, help="Number of prior games to use for rolling goalie metrics (default 5)")
    parser.add_argument("--save-predictions", type=str, default=None, help="Path to save test set predictions CSV (default: <out>/predictions_test.csv)")
    args = parser.parse_args()
    build_and_train(args)
