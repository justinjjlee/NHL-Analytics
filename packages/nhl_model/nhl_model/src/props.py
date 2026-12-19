"""Player prop projections: skater shots on goal, goals, assists, points and blocked shots; goalie saves.

Same rules as the game model: every feature for a player-game is built only from games played before it,
and unplayed (slate) rows get features from the latest state without updating it, so one code path serves
training, the walk-forward backtest (scripts/props_backtest.py) and live projection.

Model, per stat: a Poisson GLM (log link) on
  * the player's per-60 rate (EWMA, shrunk toward the previous season's F/D average with PRIOR_GAMES of
    pseudo-games) and his recent and longer-run ice time -> rate x opportunity;
  * team and opponent context (EWMA shots and goals for / against), home ice, defenceman flag.
Goalie saves: starter's shrunk save % and recent workload, the opponent's shots-for and his own team's
shots-against rates.
The count distribution is negative binomial with a dispersion fitted on the training rows (Poisson when
the data are not over-dispersed); it gives P(over) at the usual prop lines.

The backtest compares against a naive "recent average" projection, which is roughly what a prop line
starts from: there is no history of prop prices. Live DraftKings prop prices (src/espn_odds.py) are joined
to the projections by attach_prices and logged on every run, so the model can later be scored against
the market; until then a gap between model and market is not evidence of an edge.

Limits:
  * Lineups are not published pre-game. A team's skaters are those who played its most recent game,
    minus players ESPN lists as Out / IR. Late scratches and call-ups are missed.
  * Training uses the actual starting goalie; live saves use the resolved (or projected) starter.
  * No power-play time or line deployment in the box scores, so PP role changes show up only via TOI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SKATER_STATS = ["sog", "goals", "assists", "points", "blockedShots"]
LABELS = {"sog": "Shots on goal", "goals": "Goals", "assists": "Assists", "points": "Points",
          "blockedShots": "Blocked shots", "saves": "Saves"}
LINES: Dict[str, tuple] = {
    "sog": (0.5, 1.5, 2.5, 3.5, 4.5),
    "goals": (0.5, 1.5),
    "assists": (0.5, 1.5),
    "points": (0.5, 1.5, 2.5),
    "blockedShots": (0.5, 1.5, 2.5),
    "saves": (19.5, 21.5, 23.5, 25.5, 27.5, 29.5, 31.5),
}
RATE_HALFLIFE = 30.0      # games: per-60 talent is stable
TOI_LONG_HALFLIFE = 15.0
TOI_SHORT_HALFLIFE = 3.0  # role changes (promotion, PP1) show up here first
TEAM_HALFLIFE = 20.0
PRIOR_GAMES = 12.0        # shrinkage toward the F/D average, in games
LEAGUE_SV = 0.900
SV_PRIOR_SHOTS = 1000.0
# Per-game F/D averages (2023-26) for the first loaded season, which has no previous season to borrow from.
FALLBACK_MEANS = {"F": {"sog": 1.70, "goals": 0.22, "assists": 0.30, "points": 0.52, "blockedShots": 0.50, "toi": 15.5},
                  "D": {"sog": 1.27, "goals": 0.08, "assists": 0.27, "points": 0.35, "blockedShots": 1.37, "toi": 20.5}}
OUT_STATUSES = {"out", "injured reserve", "ir", "long-term injured reserve", "ltir", "suspension", "suspended"}

TEAM_CTX = ["log_team_sf", "log_team_gf", "log_opp_sa", "log_opp_ga", "log_opp_sf"]
SKATER_BASE = ["log_toi_long", "log_toi_short", "log_gp", "is_home", "is_d"] + TEAM_CTX  # league-level terms tested: bias flipped sign in 2025-26
GOALIE_FEATURES = ["log_opp_sf", "log_team_sa", "log_opp_gf", "goalie_sv_logit", "log_saves_ewm", "log_gp", "is_home"]
GOALIE_OFFSET = "log_lg_sf"  # saves scale 1:1 with league shot volume (see _team_context)
LEAGUE_DAYS = 40  # game-days in the rolling league rate


def skater_features(stat: str) -> list:
    return [f"log_r60_{stat}"] + SKATER_BASE


# ── data ──────────────────────────────────────────────────────────────────────────────────────────

def toi_minutes(s: pd.Series) -> pd.Series:
    """'MM:SS' -> minutes (float). Blank / malformed -> NaN."""
    parts = s.astype(str).str.split(":", n=1, expand=True)
    if parts.shape[1] < 2:
        return pd.Series(np.nan, index=s.index)
    return pd.to_numeric(parts[0], errors="coerce") + pd.to_numeric(parts[1], errors="coerce") / 60.0


def load_player_games(box_dir, first: int = 2015, last: int = 2100) -> pd.DataFrame:
    """One row per player who played in a completed game (latest/box/*_box_player.csv + *_box.csv)."""
    from .data import load_box_games

    cols = {"playerId", "position", "gameid", "teamloc", "toi", "goals", "assists", "points", "sog",
            "blockedShots", "starter", "saves", "shotsAgainst", "name.default"}
    frames = []
    for f in sorted(Path(box_dir).glob("*_box_player.csv")):
        y = int(f.name[:4])
        if first <= y <= last:
            frames.append(pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False))
    if not frames:
        raise FileNotFoundError(f"no *_box_player.csv in {box_dir} for seasons {first}-{last}")
    p = pd.concat(frames, ignore_index=True).drop_duplicates(["gameid", "playerId"])
    p = p.rename(columns={"name.default": "name"})
    p["toi"] = toi_minutes(p["toi"])
    p = p[p["toi"] > 0]
    games = load_box_games(box_dir, first, last)[["game_pk", "season", "game_type", "game_date", "home_team",
                                                  "away_team"]]
    p = p.merge(games, left_on="gameid", right_on="game_pk", how="inner").drop(columns="game_pk")
    home = p["teamloc"] == "home"
    p["team"] = np.where(home, p["home_team"], p["away_team"])
    p["opp"] = np.where(home, p["away_team"], p["home_team"])
    p["starter"] = p["starter"].astype(str).str.lower() == "true"
    return p.drop(columns=["home_team", "away_team"]).reset_index(drop=True)


def slate_rows(players: pd.DataFrame, slate: pd.DataFrame, injuries: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Projected participants for unplayed games.

    slate: game_pk, game_date, home_team, away_team, season and optionally goalie_id_home/away (+ goalie_source_*).
    Skaters = those who played the team's most recent game (and whose most recent game was for that team,
    so traded players move with the trade). Goalie = the slate's starter, else the goalie who started last.
    Players ESPN lists as Out / IR are dropped; Day-To-Day players are kept and flagged.
    """
    rows = []
    last_game = players.sort_values("game_date").groupby("team")["gameid"].last()
    last_team = players.sort_values("game_date").groupby("playerId")["team"].last()
    meta = players.sort_values("game_date").groupby("playerId")[["name", "position"]].last()
    inj = _injury_keys(injuries)
    for g in slate.itertuples(index=False):
        for side, team, opp in (("home", g.home_team, g.away_team), ("away", g.away_team, g.home_team)):
            if team not in last_game:
                continue
            last = players[(players["gameid"] == last_game[team]) & (players["team"] == team)]
            sk = last[(last["position"] != "G") & last["playerId"].map(last_team).eq(team)]
            ids = list(sk["playerId"])
            gid = getattr(g, f"goalie_id_{side}", None)
            if gid is None or pd.isna(gid):
                st = last[(last["position"] == "G") & last["starter"]]
                gid = st["playerId"].iloc[0] if len(st) else None
            gsrc = getattr(g, f"goalie_source_{side}", None)
            for pid in ids + ([int(gid)] if gid is not None else []):
                name, pos = meta.loc[pid, ["name", "position"]] if pid in meta.index else (None, "G")
                status = inj.get((team, _name_key(name)), "")
                if status.lower() in OUT_STATUSES:
                    continue
                rows.append({"playerId": int(pid), "position": pos, "name": name, "gameid": g.game_pk,
                             "teamloc": side, "team": team, "opp": opp, "season": g.season,
                             "game_date": pd.Timestamp(g.game_date), "starter": pos == "G",
                             "injury_status": status, "goalie_source": gsrc if pos == "G" else None})
    out = pd.DataFrame(rows)
    if len(out):
        out["game_date"] = pd.to_datetime(out["game_date"], utc=True)
    return out


def _name_key(name) -> str:
    """'Brad Marchand' and 'B. Marchand' -> 'b marchand'."""
    if not isinstance(name, str) or not name.strip():
        return ""
    parts = name.replace(".", " ").split()
    return f"{parts[0][0]} {' '.join(parts[1:])}".lower() if len(parts) > 1 else parts[0].lower()


def _injury_keys(injuries: Optional[pd.DataFrame]) -> dict:
    if injuries is None or injuries.empty:
        return {}
    return {(r.team, _name_key(r.player)): str(r.status or "") for r in injuries.itertuples()}


# ── features ──────────────────────────────────────────────────────────────────────────────────────

def _prior_ewm(df: pd.DataFrame, by: str, cols: list, halflife: float) -> pd.DataFrame:
    """EWMA over strictly earlier rows of the same group (shift first). df must be sorted by date."""
    prev = df.groupby(by, sort=False)[cols].shift()
    prev[by] = df[by]
    out = prev.groupby(by, sort=False)[cols].ewm(halflife=halflife, ignore_na=True).mean()
    return out.reset_index(level=0, drop=True).reindex(df.index)


def _team_context(p: pd.DataFrame) -> pd.DataFrame:
    """Prior-only team EWMAs per (gameid, team): shots/goals for and against. Unplayed games have NaN stats
    (min_count=1 keeps them NaN instead of 0) so they never update the state."""
    g = p[p["position"] != "G"].groupby(["gameid", "team"], sort=False)
    tg = pd.concat([g[["game_date", "opp"]].first(),
                    g[["sog", "goals"]].sum(min_count=1).rename(columns={"sog": "sf", "goals": "gf"})],
                   axis=1).reset_index()
    opp = tg[["gameid", "team", "sf", "gf"]].rename(columns={"team": "opp", "sf": "sa", "gf": "ga"})
    tg = tg.merge(opp, on=["gameid", "opp"], how="left")
    tg = tg.sort_values(["game_date", "gameid"], kind="mergesort").reset_index(drop=True)
    ew = _prior_ewm(tg, "team", ["sf", "sa", "gf", "ga"], TEAM_HALFLIFE)
    # League per-team-game rates over the previous LEAGUE_DAYS game-days (earlier dates only).
    # Team context is used relative to these: league-wide shot volume has fallen ~15% since 2021, and
    # absolute team and opponent rates both carry that, so their summed elasticity (>1) double-counted it.
    day = tg["game_date"].dt.normalize()
    daily = tg.groupby(day)[["sf", "gf"]].agg(["sum", "count"])
    roll = daily.rolling(LEAGUE_DAYS, min_periods=5).sum().shift()
    lg = pd.DataFrame({c: roll[(c, "sum")] / roll[(c, "count")] for c in ("sf", "gf")}).ffill().bfill()
    lg = lg.fillna({"sf": 30.0, "gf": 3.0}).reindex(day).set_axis(tg.index)
    tg["lg_sf"], tg["lg_gf"] = lg["sf"], lg["gf"]
    for c, base in (("sf", "sf"), ("sa", "sf"), ("gf", "gf"), ("ga", "gf")):
        tg[f"{c}_ew"] = ew[c].fillna(lg[base])
    return tg[["gameid", "team", "sf_ew", "sa_ew", "gf_ew", "ga_ew", "lg_sf", "lg_gf"]]


def build_prop_features(p: pd.DataFrame) -> pd.DataFrame:
    """p: load_player_games() rows, optionally with slate_rows() appended (stats NaN). Returns p with
    model features; nothing for a row depends on that row's own stats."""
    p = p.copy()
    p["game_date"] = pd.to_datetime(p["game_date"], utc=True)
    p = p.sort_values(["game_date", "gameid", "playerId"], kind="mergesort").reset_index(drop=True)
    p["pos_group"] = np.where(p["position"] == "G", "G", np.where(p["position"] == "D", "D", "F"))
    p["is_home"] = (p["teamloc"] == "home").astype(int)
    p["is_d"] = (p["pos_group"] == "D").astype(int)

    # team / opponent context
    tc = _team_context(p)
    p = p.merge(tc, on=["gameid", "team"], how="left")
    oc = tc.drop(columns=["lg_sf", "lg_gf"]).rename(columns={"team": "opp", "sf_ew": "o_sf_ew", "sa_ew": "o_sa_ew",
                                                              "gf_ew": "o_gf_ew", "ga_ew": "o_ga_ew"})
    p = p.merge(oc, on=["gameid", "opp"], how="left")
    # context relative to the league rate (log ratios; 0 = league average)
    lg = lambda c: np.log(p[c].clip(lower=0.5))  # a team's first game can leave a goals EWMA at 0
    lsf, lgf = lg("lg_sf"), lg("lg_gf")
    p["log_lg_sf"], p["log_lg_gf"] = lsf, lgf
    p["log_team_sf"], p["log_team_gf"] = lg("sf_ew") - lsf, lg("gf_ew") - lgf
    p["log_team_sa"] = lg("sa_ew") - lsf
    p["log_opp_sa"], p["log_opp_ga"] = lg("o_sa_ew") - lsf, lg("o_ga_ew") - lgf
    p["log_opp_sf"], p["log_opp_gf"] = lg("o_sf_ew") - lsf, lg("o_gf_ew") - lgf

    # previous season's F/D per-game means (never the current season's, which would include this game)
    sk = p[p["pos_group"] != "G"]
    pm = sk.groupby(["season", "pos_group"])[SKATER_STATS + ["toi"]].mean()
    pm = pm.reset_index().assign(season=lambda d: d["season"] + 1).set_index(["season", "pos_group"])
    key = pd.MultiIndex.from_arrays([p["season"], p["pos_group"]])
    fb = pd.DataFrame(FALLBACK_MEANS).T.reindex(p["pos_group"])[pm.columns]
    prior_mean = pd.DataFrame(np.where(pm.reindex(key).isna(), fb.to_numpy(), pm.reindex(key).to_numpy()),
                              columns=pm.columns, index=p.index)

    # player history (all prior games, across seasons)
    n_prev = p.groupby("playerId", sort=False)["toi"].transform(lambda s: s.shift().notna().cumsum())
    p["log_gp"] = np.log1p(n_prev)
    toi_long = _prior_ewm(p, "playerId", ["toi"], TOI_LONG_HALFLIFE)["toi"]
    toi_short = _prior_ewm(p, "playerId", ["toi"], TOI_SHORT_HALFLIFE)["toi"]
    rate = _prior_ewm(p, "playerId", SKATER_STATS + ["toi"], RATE_HALFLIFE)
    n_eff = n_prev.clip(upper=3 * RATE_HALFLIFE)  # an EWMA's effective sample size is bounded
    skater = p["pos_group"] != "G"
    for c in SKATER_STATS:
        num = rate[c].fillna(0) * n_eff + prior_mean[c] * PRIOR_GAMES
        den = rate["toi"].fillna(0) * n_eff + prior_mean["toi"] * PRIOR_GAMES
        p[f"r60_{c}"] = np.where(skater, 60.0 * num / den, np.nan)
        p[f"log_r60_{c}"] = np.log(p[f"r60_{c}"].clip(lower=1e-3))
        p[f"avg_{c}"] = np.where(skater, num / (n_eff + PRIOR_GAMES), np.nan)  # naive per-game baseline
    p["toi_long"] = toi_long.fillna(prior_mean["toi"])
    p["toi_short"] = toi_short.fillna(p["toi_long"])
    p["log_toi_long"] = np.log(p["toi_long"].clip(lower=1.0))
    p["log_toi_short"] = np.log(p["toi_short"].clip(lower=1.0))
    p["proj_toi"] = 0.5 * p["toi_long"] + 0.5 * p["toi_short"]

    # goalies: shrunk career save % (prior starts only) and recent workload
    g = p["pos_group"] == "G"
    gp = p[g & (p["starter"] | p["saves"].notna())].copy()
    sv = gp.groupby("playerId", sort=False)["saves"].transform(lambda s: s.shift().fillna(0).cumsum())
    sa = gp.groupby("playerId", sort=False)["shotsAgainst"].transform(lambda s: s.shift().fillna(0).cumsum())
    svp = (sv + LEAGUE_SV * SV_PRIOR_SHOTS) / (sa + SV_PRIOR_SHOTS)
    p.loc[gp.index, "goalie_sv"] = svp
    p.loc[gp.index, "goalie_sv_logit"] = np.log(svp / (1 - svp))
    sev = _prior_ewm(gp.assign(s=gp["saves"].where(gp["starter"])), "playerId", ["s"], 10.0)["s"]
    # a goalie with no prior starts: opponent's shot rate times league save %
    p.loc[gp.index, "avg_saves"] = sev.fillna(p.loc[gp.index, "o_sf_ew"] * LEAGUE_SV)
    p.loc[gp.index, "log_saves_ewm"] = np.log(p.loc[gp.index, "avg_saves"].clip(lower=5)) - p.loc[gp.index, "log_lg_sf"]
    return p


# ── model ─────────────────────────────────────────────────────────────────────────────────────────

class CountModel:
    """Poisson GLM for the mean + negative-binomial dispersion for the tails.

    offset: optional column holding log exposure with a fixed coefficient of 1 (fitted as a rate y / exp(offset)
    with weight exp(offset), the standard equivalent of a GLM offset)."""

    def __init__(self, features: list, offset: Optional[str] = None, alpha: float = 1e-4):
        self.features, self.offset = features, offset
        self.pipe = Pipeline([("scaler", StandardScaler()), ("reg", PoissonRegressor(alpha=alpha, max_iter=500))])
        self.disp = 0.0

    def _exposure(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(X[self.offset].to_numpy(float)) if self.offset else np.ones(len(X))

    def fit(self, X: pd.DataFrame, y) -> "CountModel":
        y = np.asarray(y, float)
        e = self._exposure(X)
        self.pipe.fit(X[self.features], y / e, reg__sample_weight=e)
        mu = self.predict(X)
        # method of moments: Var = mu + disp * mu^2
        self.disp = float(max(0.0, np.mean((y - mu) ** 2 - mu) / np.mean(mu ** 2)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._exposure(X) * self.pipe.predict(X[self.features])

    def p_over(self, mu, line: float) -> np.ndarray:
        return p_over(mu, line, self.disp)

    def logpmf(self, mu, y) -> np.ndarray:
        return count_logpmf(y, mu, self.disp)


def _nb_params(mu, disp):
    n = 1.0 / disp
    return n, n / (n + np.asarray(mu, float))


def p_over(mu, line: float, disp: float = 0.0) -> np.ndarray:
    """P(Y > line) for a half-integer line, Y ~ NB(mean mu, Var = mu + disp mu^2), Poisson when disp ~ 0."""
    k = np.floor(line)
    mu = np.asarray(mu, float)
    if disp < 1e-6:
        return sps.poisson.sf(k, mu)
    n, pr = _nb_params(mu, disp)
    return sps.nbinom.sf(k, n, pr)


def count_logpmf(y, mu, disp: float = 0.0) -> np.ndarray:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-9, None)
    if disp < 1e-6:
        return sps.poisson.logpmf(y, mu)
    n, pr = _nb_params(mu, disp)
    return sps.nbinom.logpmf(y, n, pr)


def make_model(stat: str) -> CountModel:
    return CountModel(GOALIE_FEATURES, offset=GOALIE_OFFSET) if stat == "saves" else CountModel(skater_features(stat))


def training_rows(f: pd.DataFrame, stat: str) -> pd.DataFrame:
    if stat == "saves":
        return f[(f["pos_group"] == "G") & f["starter"] & f["saves"].notna()].dropna(
            subset=GOALIE_FEATURES + [GOALIE_OFFSET])
    return f[(f["pos_group"] != "G") & f[stat].notna()].dropna(subset=skater_features(stat))


def fit_models(train: pd.DataFrame, stats: Iterable[str] = tuple(SKATER_STATS) + ("saves",)) -> Dict[str, CountModel]:
    models = {}
    for s in stats:
        rows = training_rows(train, s)
        models[s] = make_model(s).fit(rows, rows[s])
    return models


def project(f: pd.DataFrame, models: Dict[str, CountModel]) -> pd.DataFrame:
    """Means and P(over) at LINES for each row (skater stats for skaters, saves for goalies)."""
    out = f.copy()
    sk, gl = out["pos_group"] != "G", (out["pos_group"] == "G")
    for s, m in models.items():
        mask = gl if s == "saves" else sk
        out[f"{s}_mean"] = np.nan
        if not mask.any():
            continue
        X = out.loc[mask, m.features + ([m.offset] if m.offset else [])]
        ok = X.notna().all(axis=1)
        mu = np.full(mask.sum(), np.nan)
        mu[ok.to_numpy()] = m.predict(X[ok])
        out.loc[mask, f"{s}_mean"] = mu
        out[f"{s}_disp"] = m.disp  # lets P(over) be computed at any posted line (see attach_prices)
        for L in LINES[s]:
            col = f"p_{s}_o{L}"
            out[col] = np.nan
            out.loc[mask, col] = np.where(np.isnan(mu), np.nan, m.p_over(np.nan_to_num(mu, nan=1.0), L))
    return out


OUTPUT_COLS = ["gameid", "game_date", "team", "opp", "teamloc", "playerId", "name", "position", "injury_status",
               "goalie_source", "proj_toi"]


def predict_props(players: pd.DataFrame, slate: pd.DataFrame, injuries: Optional[pd.DataFrame] = None,
                  train_from_season: Optional[int] = None) -> pd.DataFrame:
    """Train on every completed player-game before the slate's first puck drop and project its participants."""
    first_start = pd.to_datetime(slate["game_date"], utc=True).min()
    players = players[players["game_date"] < first_start]  # a re-run for a past date sees only earlier games
    live = slate_rows(players, slate, injuries)
    if live.empty:
        return live
    hist = players[~players["gameid"].isin(live["gameid"])]
    f = build_prop_features(pd.concat([hist, live], ignore_index=True))
    is_live = f["gameid"].isin(live["gameid"]) & f["toi"].isna()
    train = f[~is_live]
    if train_from_season is not None:
        train = train[train["season"] >= train_from_season]
    models = fit_models(train)
    out = project(f[is_live], models)
    out["proj_toi"] = np.where(out["position"] == "G", np.nan, out["proj_toi"])
    stat_cols = [c for c in out.columns if c.endswith(("_mean", "_disp")) or c.startswith("p_")]
    keep = [c for c in OUTPUT_COLS if c in out] + stat_cols
    out = out[keep].rename(columns={"gameid": "game_pk"})
    num = out.select_dtypes("float").columns
    out[num] = out[num].round(4)
    return out.sort_values(["game_pk", "team", "position", "points_mean"], ascending=[True, True, True, False])


# ── market prices ─────────────────────────────────────────────────────────────────────────────────

PRICE_COLS = ["game_pk", "team", "playerId", "name", "position", "stat", "line", "two_sided", "over_price",
              "under_price", "p_over_market", "p_over_model", "model_mean", "edge", "ev_over", "ev_under",
              "over_open", "updated_utc"]


def _dec(a) -> np.ndarray:
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def attach_prices(proj: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Join sportsbook prop prices (src/espn_odds.py BOOK_COLS) to projections (predict_props output).

    Players are matched by game, team and name ('Pavel Zacha' -> 'p zacha' = 'P. Zacha'); a name that is
    ambiguous on its team is dropped. P(over) is the model's count distribution at the posted line.
      edge     = model P(over) - market P(over) (no-vig for two-sided markets)
      ev_over  = model P(over) * decimal over price - 1;  ev_under likewise (two-sided only)
    """
    if proj is None or proj.empty or book is None or book.empty:
        return pd.DataFrame(columns=PRICE_COLS)
    p = proj.assign(key=proj["name"].map(_name_key))
    p = p[~p.duplicated(["game_pk", "team", "key"], keep=False)]
    b = book.assign(key=book["espn_name"].map(_name_key))
    m = b.merge(p, on=["game_pk", "team", "key"], how="inner")
    if m.empty:
        return pd.DataFrame(columns=PRICE_COLS)
    mu, disp = np.full(len(m), np.nan), np.zeros(len(m))
    for s in m["stat"].unique():
        k = (m["stat"] == s).to_numpy()
        if f"{s}_mean" in m:
            mu[k] = m.loc[k, f"{s}_mean"].to_numpy(float)
        if f"{s}_disp" in m:
            disp[k] = m.loc[k, f"{s}_disp"].fillna(0.0).to_numpy(float)
    ok = np.isfinite(mu)
    m["model_mean"] = mu
    m["p_over_model"] = np.nan
    m.loc[ok, "p_over_model"] = [float(p_over(u, L, d)) for u, L, d in zip(mu[ok], m.loc[ok, "line"], disp[ok])]
    m["edge"] = m["p_over_model"] - m["p_over_market"]
    m["ev_over"] = m["p_over_model"] * _dec(m["over_price"]) - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        m["ev_under"] = np.where(m["two_sided"].astype(bool), (1 - m["p_over_model"]) * _dec(m["under_price"]) - 1,
                                 np.nan)
    out = m[PRICE_COLS].copy()
    num = ["p_over_market", "p_over_model", "model_mean", "edge", "ev_over", "ev_under"]
    out[num] = out[num].astype(float).round(4)
    return out.sort_values(["game_pk", "team", "name", "stat", "line"]).reset_index(drop=True)
