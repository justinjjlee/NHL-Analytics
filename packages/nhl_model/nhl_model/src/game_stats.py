"""Shot-share and starting-goalie features from the repo's player box scores (latest/box/*_box_player.csv).

All features are pre-game: built from games strictly before the one being predicted.

  shot_share_form_{home,away} : EWMA of shots-on-goal share this season, shrunk to 0.5 early on
  goalie_gsaa_{home,away}     : starter's shrunk save% minus league save%, times 30 shots
                                (~ goals saved above average per game), from all prior appearances
  goalie_known_{home,away}    : 1 if the starter came from the box score / an override, 0 if projected
  xg_share_form_{home,away}   : (optional, needs team_xg) EWMA of expected-goals share, same shrinkage

For unplayed games the starter is not known from box scores. Pass `starters` (game_pk ->
(home_goalie_id, away_goalie_id)) once lineups are confirmed. Otherwise the team's most
frequent starter over its last 10 games is used, with a switch to the other goalie on the
second night of a back-to-back. Projected starters are the main weakness of live predictions:
the market prices confirmed starters.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

LEAGUE_SV = 0.900
SV_PRIOR_SHOTS = 1000.0  # shrinkage: a goalie needs ~1000 shots before his record moves the estimate halfway
SHOT_HALFLIFE = 15.0
SHOT_PRIOR_GAMES = 8.0
STAT_FEATURES = ["shot_share_diff", "goalie_gsaa_diff"]
XG_FEATURES = ["xg_share_diff"]


def load_player_box(box_dir) -> pd.DataFrame:
    frames = []
    for f in sorted(Path(box_dir).glob("*_box_player.csv")):
        cols = ["playerId", "position", "gameid", "teamloc", "sog", "starter", "saves", "shotsAgainst", "name.default"]
        p = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
        frames.append(p)
    if not frames:
        return pd.DataFrame(columns=["playerId", "position", "gameid", "teamloc", "sog", "starter", "saves", "shotsAgainst"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["gameid", "playerId"])


def load_team_xg(box_dir) -> pd.DataFrame:
    """Per-game team xG from latest/box/*_box_team.csv (columns added by upstream's xG processor).
    Returns one row per gameid with xg_home / xg_away."""
    frames = []
    for f in sorted(Path(box_dir).glob("*_box_team.csv")):
        t = pd.read_csv(f, usecols=lambda c: c in ("gameid", "teamloc", "xg"), low_memory=False)
        if "xg" in t:
            frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["gameid", "xg_home", "xg_away"])
    t = pd.concat(frames).dropna().drop_duplicates(["gameid", "teamloc"])
    w = t.pivot(index="gameid", columns="teamloc", values="xg")
    return w.rename(columns={"home": "xg_home", "away": "xg_away"}).reset_index()


def _share_form(logs: pd.DataFrame, f: str, a: str) -> pd.Series:
    """Prior-only EWMA of f/(f+a) per team-season, shrunk toward 0.5."""
    grp = logs.assign(_share=logs[f] / (logs[f] + logs[a])).groupby(["team", "season"], sort=False)["_share"]
    n = grp.transform(lambda s: s.shift().notna().cumsum())
    ew = grp.transform(lambda s: s.shift().ewm(halflife=SHOT_HALFLIFE, ignore_na=True).mean())
    return (ew.fillna(0.5) * n + 0.5 * SHOT_PRIOR_GAMES) / (n + SHOT_PRIOR_GAMES)


def team_game_stats(players: pd.DataFrame) -> pd.DataFrame:
    """One row per (gameid, teamloc): skater SOG and the starting goalie's id."""
    sk = players[players["position"] != "G"].groupby(["gameid", "teamloc"])["sog"].sum().rename("sog")
    g = players[players["position"] == "G"]
    st = g[g["starter"].astype(str).str.lower() == "true"].groupby(["gameid", "teamloc"])["playerId"].first().rename("starter_id")
    return pd.concat([sk, st], axis=1).reset_index()


def _gsaa(prior_saves, prior_sa):
    sv = (prior_saves + LEAGUE_SV * SV_PRIOR_SHOTS) / (prior_sa + SV_PRIOR_SHOTS)
    return (sv - LEAGUE_SV) * 30.0


def add_shot_goalie_features(df: pd.DataFrame, players: pd.DataFrame,
                             starters: Optional[Dict[int, Tuple[int, int]]] = None,
                             team_xg: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """df must already be sorted/prepared by features.build_features (has season, game_date, b2b_*)."""
    df = df.copy()
    tg = team_game_stats(players) if len(players) else pd.DataFrame(columns=["gameid", "teamloc", "sog", "starter_id"])
    wide = tg.pivot_table(index="gameid", columns="teamloc", values=["sog", "starter_id"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    for c in ("sog_home", "sog_away", "starter_id_home", "starter_id_away"):
        if c not in wide:
            wide[c] = np.nan
    df = df.merge(wide[["sog_home", "sog_away", "starter_id_home", "starter_id_away"]],
                  left_on="game_pk", right_index=True, how="left")
    use_xg = team_xg is not None and len(team_xg) > 0
    if use_xg:
        idx = df.index
        df = df.merge(team_xg[["gameid", "xg_home", "xg_away"]], left_on="game_pk", right_on="gameid",
                      how="left").drop(columns="gameid")
        df.index = idx
    else:
        df["xg_home"] = df["xg_away"] = np.nan
    played = df["home_score"].notna() & df["away_score"].notna()
    df.loc[~played, ["sog_home", "sog_away", "xg_home", "xg_away"]] = np.nan

    # ---- shot share form (season reset, prior-only) ----
    logs = pd.concat([
        pd.DataFrame({"row": df.index, "team": df["home_team"], "season": df["season"], "d": df["game_date"],
                      "sf": df["sog_home"], "sa": df["sog_away"], "xf": df["xg_home"], "xa": df["xg_away"],
                      "side": "home"}),
        pd.DataFrame({"row": df.index, "team": df["away_team"], "season": df["season"], "d": df["game_date"],
                      "sf": df["sog_away"], "sa": df["sog_home"], "xf": df["xg_away"], "xa": df["xg_home"],
                      "side": "away"}),
    ]).sort_values(["d", "row"], kind="mergesort")
    logs["shot_share_form"] = _share_form(logs, "sf", "sa")
    logs["xg_share_form"] = _share_form(logs, "xf", "xa")

    # ---- starters: actual (played / override) or projected ----
    logs["starter"] = np.where(logs["side"] == "home", df.loc[logs["row"], "starter_id_home"].to_numpy(),
                               df.loc[logs["row"], "starter_id_away"].to_numpy())
    logs["known"] = logs["starter"].notna() & played.loc[logs["row"]].to_numpy()
    if starters:
        pk = df.loc[logs["row"], "game_pk"].to_numpy()
        for i, (k, side) in enumerate(zip(pk, logs["side"].to_numpy())):
            pid = starters.get(k, (None, None))[0 if side == "home" else 1]
            if pid is not None and not pd.isna(pid):  # an override may cover only one side
                logs.iloc[i, logs.columns.get_loc("starter")] = pid
                logs.iloc[i, logs.columns.get_loc("known")] = True
    logs = _project_starters(logs, df)

    # ---- goalie quality: starter's cumulative saves/shots from appearances strictly before this game ----
    g = players[players["position"] == "G"][["gameid", "playerId", "saves", "shotsAgainst"]].dropna()
    g = g.merge(df[["game_pk", "game_date"]], left_on="gameid", right_on="game_pk").sort_values("game_date")
    g["cum_saves"] = g.groupby("playerId")["saves"].cumsum()
    g["cum_sa"] = g.groupby("playerId")["shotsAgainst"].cumsum()
    g = g.rename(columns={"game_date": "d", "playerId": "starter"}).astype({"starter": "int64"})
    look = logs.loc[logs["starter"].notna(), ["d", "starter"]].astype({"starter": "int64"})
    look["li"] = look.index
    m = pd.merge_asof(look.sort_values("d"), g[["d", "starter", "cum_saves", "cum_sa"]], on="d", by="starter",
                      allow_exact_matches=False, direction="backward")
    logs["gsaa"] = 0.0
    logs.loc[m["li"].to_numpy(), "gsaa"] = _gsaa(m["cum_saves"].fillna(0), m["cum_sa"].fillna(0)).to_numpy()

    for side in ("home", "away"):
        part = logs[logs["side"] == side].drop_duplicates("row").set_index("row")
        df[f"shot_share_form_{side}"] = part["shot_share_form"]
        df[f"xg_share_form_{side}"] = part["xg_share_form"]
        df[f"goalie_gsaa_{side}"] = part["gsaa"]
        df[f"goalie_known_{side}"] = part["known"].astype(int)
        df[f"goalie_id_{side}"] = part["starter"]
    df["shot_share_diff"] = df["shot_share_form_home"] - df["shot_share_form_away"]
    df["goalie_gsaa_diff"] = df["goalie_gsaa_home"] - df["goalie_gsaa_away"]
    df["xg_share_diff"] = df["xg_share_form_home"] - df["xg_share_form_away"]
    return df.drop(columns=["xg_home", "xg_away"])


def _project_starters(logs: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing starters for unplayed games from recent usage."""
    logs = logs.sort_values(["d", "row"], kind="mergesort").reset_index(drop=True)
    need = logs["starter"].isna()
    if not need.any():
        return logs
    b2b = np.where(logs["side"] == "home", df.loc[logs["row"], "b2b_home"].to_numpy(),
                   df.loc[logs["row"], "b2b_away"].to_numpy()) if "b2b_home" in df else np.zeros(len(logs))
    history: Dict[str, list] = {}
    for i in range(len(logs)):
        team = logs.at[i, "team"]
        hist = history.setdefault(team, [])
        if need.iat[i] and hist:
            recent = pd.Series(hist[-10:])
            ranked = recent.value_counts().index.tolist()
            pick = ranked[0]
            if b2b[i] and hist[-1] == pick and len(ranked) > 1:
                pick = ranked[1]  # backup usually starts the second night of a back-to-back
            logs.at[i, "starter"] = pick
        if pd.notna(logs.at[i, "starter"]):
            hist.append(logs.at[i, "starter"])
    return logs
