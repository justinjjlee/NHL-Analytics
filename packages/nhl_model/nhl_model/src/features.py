"""Pre-game feature engineering.

Every feature for a game is computed only from games that finished *before* it.
Games without a final score (unplayed / future) still receive features built from
the current state, but never update that state, so the same function serves both
training and live prediction.

Fixes vs. the previous version (see scripts/backtest.py for the evidence):
  * season averages no longer include the game being predicted (target leakage)
  * "season" stats reset each season instead of averaging over every season loaded
  * Elo has home-ice advantage, margin-of-victory scaling and between-season
    regression to the mean; unplayed games no longer distort ratings
  * rest days are capped and a back-to-back flag is added (offseason gaps of
    150+ days were being fed raw into a linear model)
  * vectorized: ~1s instead of ~90s for 6k games
"""
import numpy as np
import pandas as pd

# Features used by the moneyline model. Chosen by walk-forward backtest, not in-sample fit.
FEATURES = [
    "elo_diff",
    "form_diff",
    "gf_form_home", "ga_form_home", "gf_form_away", "ga_form_away",
    "rest_days_home", "rest_days_away", "b2b_home", "b2b_away",
    "playoff",
]

LEAGUE_MEAN_GOALS = 3.0
LEAGUE_RATE_GAMES = 600  # ~half a season of league-wide games
# Totals models also need the scoring environment: league scoring has drifted ~0.7 goals/game since
# 2013, and a model fitted on all seasons otherwise predicts totals ~0.2 goals low (backtest 2025-26).
TOTALS_EXTRA = ["league_goals_rate"]


def infer_season(game_date: pd.Series) -> pd.Series:
    """NHL season label = calendar year the season starts in (Oct 2024 - Jun 2025 -> 2024)."""
    d = pd.to_datetime(game_date)
    return np.where(d.dt.month >= 8, d.dt.year, d.dt.year - 1)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if "season" not in df:
        df["season"] = infer_season(df["game_date"])
    sort_cols = ["game_date"] + (["game_pk"] if "game_pk" in df else [])
    return df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def _played(df: pd.DataFrame) -> pd.Series:
    return df["home_score"].notna() & df["away_score"].notna()


def compute_elo(df: pd.DataFrame, k: float = 8.0, initial: float = 1500.0, hfa: float = 30.0,
                season_regress: float = 0.25, mov: bool = True) -> pd.DataFrame:
    """Add pre-game Elo ratings (elo_home, elo_away, elo_diff, elo_prob_home).

    Defaults were tuned on 2022-23 only (2021-22 burn-in), then held fixed for 2024+ tests.
    elo_diff includes home-ice advantage, so elo_prob_home is a usable baseline on its own.
    """
    df = _prep(df)
    played = _played(df).to_numpy()
    rating, last_season = {}, {}
    eh = np.empty(len(df))
    ea = np.empty(len(df))
    for i, (h, a, s, hs, as_) in enumerate(zip(df["home_team"], df["away_team"], df["season"],
                                               df["home_score"], df["away_score"])):
        for t in (h, a):
            if t not in rating:
                rating[t] = initial
            elif last_season[t] != s:
                rating[t] = initial + (1 - season_regress) * (rating[t] - initial)
            last_season[t] = s
        rh, ra = rating[h], rating[a]
        eh[i], ea[i] = rh, ra
        if not played[i]:
            continue
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + hfa - ra) / 400.0))
        res_h = 1.0 if hs > as_ else 0.0
        mult = 1.0
        if mov:
            # 538-style MOV multiplier with autocorrelation correction
            winner_diff = (rh + hfa - ra) if res_h == 1.0 else (ra - rh - hfa)
            mult = np.log(abs(hs - as_) + 1) * (2.2 / (winner_diff * 0.001 + 2.2))
        delta = k * mult * (res_h - exp_h)
        rating[h] = rh + delta
        rating[a] = ra - delta
    df["elo_home"] = eh
    df["elo_away"] = ea
    df["elo_diff"] = eh + hfa - ea
    df["elo_prob_home"] = 1.0 / (1.0 + 10 ** (-df["elo_diff"] / 400.0))
    return df


def _team_logs(df: pd.DataFrame) -> pd.DataFrame:
    """Long format: one row per (game, team)."""
    common = {"row": df.index, "game_date": df["game_date"], "season": df["season"]}
    home = pd.DataFrame({**common, "team": df["home_team"], "gf": df["home_score"], "ga": df["away_score"], "is_home": True})
    away = pd.DataFrame({**common, "team": df["away_team"], "gf": df["away_score"], "ga": df["home_score"], "is_home": False})
    logs = pd.concat([home, away], ignore_index=True)
    logs["win"] = np.where(logs["gf"].notna(), (logs["gf"] > logs["ga"]).astype(float), np.nan)
    return logs.sort_values(["game_date", "row"], kind="mergesort")


def rolling_team_stats(df: pd.DataFrame, window: int = 5, halflife: float = 10.0,
                       prior_games: float = 5.0) -> pd.DataFrame:
    """Leak-free per-team form features, reset every season.

    Columns produced for both _home and _away:
      gf_roll / ga_roll / win_pct_roll : mean over the previous `window` played games this season
      gf_season_avg / ga_season_avg    : mean over all previous played games this season
      gf_form / ga_form                : EWMA goal rates shrunk toward league mean early in season
      rest_days (capped at 4), b2b (played the previous day)
    plus form_diff and playoff.
    """
    df = _prep(df)
    logs = _team_logs(df)
    grp = logs.groupby(["team", "season"], sort=False)

    def prior(col, fn):
        # shift(1): only strictly earlier games contribute
        return grp[col].transform(lambda s: fn(s.shift()))

    for c in ("gf", "ga", "win"):
        logs[f"{c}_roll"] = prior(c, lambda s: s.rolling(window, min_periods=1).mean())
    for c in ("gf", "ga"):
        logs[f"{c}_season_avg"] = prior(c, lambda s: s.expanding().mean())
        n_prev = prior(c, lambda s: s.notna().cumsum())
        ew = prior(c, lambda s: s.ewm(halflife=halflife, ignore_na=True).mean())
        logs[f"{c}_form"] = (ew.fillna(LEAGUE_MEAN_GOALS) * n_prev + LEAGUE_MEAN_GOALS * prior_games) / (n_prev + prior_games)
    logs = logs.rename(columns={"win_roll": "win_pct_roll"})

    prev = logs.groupby("team", sort=False)["game_date"].shift()
    rest = (logs["game_date"] - prev).dt.total_seconds() / 86400.0
    logs["b2b"] = (rest < 1.5).astype(int)
    logs["rest_days"] = rest.clip(upper=4).fillna(4).round()

    cols = ["gf_roll", "ga_roll", "win_pct_roll", "gf_season_avg", "ga_season_avg",
            "gf_form", "ga_form", "rest_days", "b2b"]
    for side, is_home in (("home", True), ("away", False)):
        part = logs[logs["is_home"] == is_home].set_index("row")[cols]
        for c in cols:
            df[f"{c}_{side}"] = part[c]
    df["form_diff"] = (df["gf_form_home"] - df["ga_form_home"]) - (df["gf_form_away"] - df["ga_form_away"])
    if "game_type" in df:
        df["playoff"] = (df["game_type"] == 3).astype(int)
    else:
        df["playoff"] = (df["game_pk"].astype("int64") // 10000 % 100 == 3).astype(int) if "game_pk" in df else 0
    return df


def add_league_rates(df: pd.DataFrame, n: int = LEAGUE_RATE_GAMES) -> pd.DataFrame:
    """league_goals_rate: mean total goals over the previous n played games league-wide (prior-only)."""
    df = df.copy()
    total = (df["home_score"] + df["away_score"]).where(_played(df))
    df["league_goals_rate"] = total.shift().rolling(n, min_periods=100).mean().ffill().fillna(2 * LEAGUE_MEAN_GOALS)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: Elo + form + league scoring rate. Safe on a mix of played and unplayed games."""
    return add_league_rates(rolling_team_stats(compute_elo(df)))


def add_goalie_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    # Enrich dataframe with starting goalie ids and rolling save percentage features using ESPN boxscores.
    # NOTE: uses the *actual* starter from the boxscore, which is not known before puck drop for
    # unplayed games. Not part of FEATURES until a pre-game confirmed-starter source is wired in.
    df = df.copy()
    df["goalie_id_home"] = None
    df["goalie_id_away"] = None
    df["goalie_sv_pct_home_roll"] = np.nan
    df["goalie_sv_pct_away_roll"] = np.nan
    df["goalie_games_home_roll"] = 0
    df["goalie_games_away_roll"] = 0

    goalie_cache = {}

    from .boxscore import get_starting_goalies, get_goalie_rolling_stats

    for idx, row in df.iterrows():
        pk = row["game_pk"]
        game_date = row["game_date"]
        try:
            home_gid, away_gid = get_starting_goalies(pk)
        except Exception:
            home_gid, away_gid = (None, None)
        df.at[idx, "goalie_id_home"] = home_gid
        df.at[idx, "goalie_id_away"] = away_gid

        def fetch_roll(gid):
            key = (gid, window, pd.to_datetime(game_date).strftime("%Y-%m-%d"))
            if gid is None:
                return (None, 0)
            if key in goalie_cache:
                return goalie_cache[key]
            try:
                gs = get_goalie_rolling_stats(gid, pd.to_datetime(game_date), window=window)
                goalie_cache[key] = (gs.get("sv_pct"), gs.get("games"))
            except Exception:
                goalie_cache[key] = (None, 0)
            return goalie_cache[key]

        svh, gh = fetch_roll(home_gid)
        sva, ga = fetch_roll(away_gid)
        df.at[idx, "goalie_sv_pct_home_roll"] = svh
        df.at[idx, "goalie_games_home_roll"] = gh
        df.at[idx, "goalie_sv_pct_away_roll"] = sva
        df.at[idx, "goalie_games_away_roll"] = ga

    return df
