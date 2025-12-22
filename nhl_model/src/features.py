import pandas as pd
import numpy as np
from collections import defaultdict


def compute_elo(df: pd.DataFrame, k: float = 20.0, initial: float = 1500.0) -> pd.DataFrame:
    # Ensure sorted by date
    df = df.sort_values("game_date").copy()
    elo = defaultdict(lambda: initial)
    elo_h = []
    elo_a = []
    for _, row in df.iterrows():
        h = row["home_team"]
        a = row["away_team"]
        eh = elo[h]
        ea = elo[a]
        elo_h.append(eh)
        elo_a.append(ea)
        # expected
        exp_h = 1 / (1 + 10 ** ((ea - eh) / 400.0))
        # result
        res_h = 1.0 if row["home_score"] > row["away_score"] else (0.5 if row["home_score"] == row["away_score"] else 0.0)
        elo[h] = eh + k * (res_h - exp_h)
        elo[a] = ea + k * ((1.0 - res_h) - (1 - exp_h))
    df["elo_home"] = elo_h
    df["elo_away"] = elo_a
    df["elo_diff"] = df["elo_home"] - df["elo_away"]
    return df


def rolling_team_stats(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    # compute per-team rolling gf/ga/win_pct over previous games
    df = df.sort_values("game_date").copy()

    # build team game logs
    records = []
    for _, r in df.iterrows():
        records.append({"team": r["home_team"], "opponent": r["away_team"], "gf": r["home_score"], "ga": r["away_score"], "win": int(r["home_score"]>r["away_score"]), "game_date": r["game_date"], "shared_id": r["game_pk"], "is_home": True})
        records.append({"team": r["away_team"], "opponent": r["home_team"], "gf": r["away_score"], "ga": r["home_score"], "win": int(r["away_score"]>r["home_score"]), "game_date": r["game_date"], "shared_id": r["game_pk"], "is_home": False})
    logs = pd.DataFrame(records).sort_values(["team", "game_date"]) 

    logs["gf_roll"] = logs.groupby("team")["gf"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    logs["ga_roll"] = logs.groupby("team")["ga"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    logs["win_pct_roll"] = logs.groupby("team")["win"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())

    # season averages for now = cumulative season mean
    logs["gf_season_avg"] = logs.groupby("team")["gf"].transform(lambda s: s.expanding().mean())
    logs["ga_season_avg"] = logs.groupby("team")["ga"].transform(lambda s: s.expanding().mean())

    # merge back to original df
    def get_stat(row, col):
        team = row["home_team"]
        # find the last log entry for that team with same game_pk and is_home True
        sel = logs[(logs["team"] == team) & (logs["shared_id"] == row["game_pk"]) & (logs["is_home"] == True)]
        if sel.empty:
            return np.nan
        return sel.iloc[0][col]

    df["gf_roll_home"] = df.apply(lambda r: get_stat(r, "gf_roll"), axis=1)
    df["ga_roll_home"] = df.apply(lambda r: get_stat(r, "ga_roll"), axis=1)
    df["win_pct_roll_home"] = df.apply(lambda r: get_stat(r, "win_pct_roll"), axis=1)
    df["gf_season_avg_home"] = df.apply(lambda r: get_stat(r, "gf_season_avg"), axis=1)
    df["ga_season_avg_home"] = df.apply(lambda r: get_stat(r, "ga_season_avg"), axis=1)

    df["gf_roll_away"] = df.apply(lambda r: get_stat(r, "gf_roll") if False else np.nan, axis=1)
    # simpler: look up away entries
    def get_away_stat(row, col):
        team = row["away_team"]
        sel = logs[(logs["team"] == team) & (logs["shared_id"] == row["game_pk"]) & (logs["is_home"] == False)]
        if sel.empty:
            return np.nan
        return sel.iloc[0][col]

    df["gf_roll_away"] = df.apply(lambda r: get_away_stat(r, "gf_roll"), axis=1)
    df["ga_roll_away"] = df.apply(lambda r: get_away_stat(r, "ga_roll"), axis=1)
    df["win_pct_roll_away"] = df.apply(lambda r: get_away_stat(r, "win_pct_roll"), axis=1)
    df["gf_season_avg_away"] = df.apply(lambda r: get_away_stat(r, "gf_season_avg"), axis=1)
    df["ga_season_avg_away"] = df.apply(lambda r: get_away_stat(r, "ga_season_avg"), axis=1)

    # rest days simple measure: days since last game for each team
    last_game = {}
    rest_home = []
    rest_away = []
    for _, r in df.iterrows():
        hd = r["home_team"]
        ad = r["away_team"]
        date = r["game_date"]
        rh = (date - last_game.get(hd, date)).days if hd in last_game else 0
        ra = (date - last_game.get(ad, date)).days if ad in last_game else 0
        rest_home.append(rh)
        rest_away.append(ra)
        last_game[hd] = date
        last_game[ad] = date
    df["rest_days_home"] = rest_home
    df["rest_days_away"] = rest_away

    return df


def add_goalie_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    # Enrich dataframe with starting goalie ids and rolling save percentage features using ESPN boxscores
    df = df.copy()
    # default columns
    df["goalie_id_home"] = None
    df["goalie_id_away"] = None
    df["goalie_sv_pct_home_roll"] = np.nan
    df["goalie_sv_pct_away_roll"] = np.nan
    df["goalie_games_home_roll"] = 0
    df["goalie_games_away_roll"] = 0

    # local cache to avoid repeated network calls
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

        # fetch rolling stats with caching keyed by (goalie_id, window, date)
        def fetch_roll(gid):
            key = (gid, window, pd.to_datetime(game_date).strftime("%Y-%m-%d"))
            if gid is None:
                return (None, 0)
            if key in goalie_cache:
                return goalie_cache[key]
            try:
                gs = get_goalie_rolling_stats(gid, pd.to_datetime(game_date), window=window)
                goalie_cache[key] = (gs.get("sv_pct"), gs.get("games"))
                return goalie_cache[key]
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
