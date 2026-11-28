"""Regression tests for the model-integrity bugs found in the audit (see scripts/backtest.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from src.evaluate import simulate_bets
from src.features import FEATURES, build_features
from src import nhl_api

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def synthetic_schedule(n_days=120, seed=0, start="2024-10-10"):
    rng = np.random.default_rng(seed)
    strength = dict(zip(TEAMS, np.linspace(-0.6, 0.6, len(TEAMS))))
    rows, pk = [], 2024020001
    for d in range(n_days):
        order = rng.permutation(TEAMS)
        for h, a in zip(order[::2], order[1::2]):
            lam_h, lam_a = np.exp(1.1 + strength[h] - strength[a] + 0.05), np.exp(1.1 + strength[a] - strength[h])
            # 7:30pm ET = 00:30 UTC next day: exercises the Eastern-date logic
            ts = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=d, hours=24, minutes=30)
            rows.append({"game_pk": pk, "game_date": ts, "home_team": h, "away_team": a,
                         "home_score": rng.poisson(lam_h), "away_score": rng.poisson(lam_a)})
            pk += 1
    df = pd.DataFrame(rows).astype({"home_score": float, "away_score": float})
    ties = df.home_score == df.away_score
    df.loc[ties, "home_score"] += 1  # no ties in the NHL
    return df


def test_features_do_not_use_the_games_own_result():
    df = synthetic_schedule()
    target = df.index[300]
    a = build_features(df).set_index("game_pk")
    df2 = df.copy()
    df2.loc[target, ["home_score", "away_score"]] = [15.0, 0.0]
    b = build_features(df2).set_index("game_pk")
    pk = df.loc[target, "game_pk"]
    cols = FEATURES + ["gf_season_avg_home", "ga_season_avg_home", "gf_roll_home", "elo_home"]
    pd.testing.assert_series_equal(a.loc[pk, cols], b.loc[pk, cols])


def test_first_game_has_no_information_about_itself():
    f = build_features(synthetic_schedule())
    first = f.iloc[0]
    assert np.isnan(first["gf_season_avg_home"])  # used to equal the game's own goals
    assert first["gf_form_home"] == pytest.approx(3.0)


def test_season_stats_reset_between_seasons():
    s1 = synthetic_schedule(60, start="2023-10-10")
    s2 = synthetic_schedule(60, seed=1, start="2024-10-10")
    s2["game_pk"] += 10_000
    f = build_features(pd.concat([s1, s2], ignore_index=True))
    first_new = f[f.season == 2024].iloc[0]  # both teams' first game of the new season
    assert np.isnan(first_new["gf_season_avg_home"]) and np.isnan(first_new["gf_season_avg_away"])
    assert first_new["gf_form_home"] == pytest.approx(3.0)


def test_unplayed_games_get_distinct_features_and_dont_move_elo():
    df = synthetic_schedule()
    df.loc[df.index[-3:], ["home_score", "away_score"]] = np.nan
    f = build_features(df)
    future = f.tail(3)
    assert future[FEATURES].notna().all().all()
    assert future["elo_diff"].nunique() == 3
    # elo state unchanged by unplayed games: replaying with them removed gives the same pre-game ratings
    g = build_features(df.iloc[:-1])
    assert f.iloc[-2]["elo_home"] == pytest.approx(g.iloc[-1]["elo_home"])


def test_predict_slate_uses_eastern_date_and_differentiates_games():
    from predict_tomorrow import predict_slate

    df = synthetic_schedule()
    last_utc = df.game_date.max()
    target = (last_utc.tz_convert("America/New_York").tz_localize(None)).normalize()
    on_target = df.game_date.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None) == target
    df.loc[on_target, ["home_score", "away_score"]] = np.nan
    out = predict_slate(df, target, players=synthetic_players(df[~on_target])[0])
    assert len(out) == on_target.sum() == 3  # 00:30 UTC games were silently dropped before
    assert out["pred_home_win_prob"].nunique() == 3
    assert not out["already_final"].any()


class _Resp:
    def __init__(self, body):
        self.status_code, self._b = 200, body

    def json(self):
        return self._b

    def raise_for_status(self):
        pass


def test_nhle_schedule_parses_scores_and_dedupes(monkeypatch):
    def game(gid, day, state, hs, as_):
        return {"id": gid, "gameType": 2, "startTimeUTC": f"{day}T23:00:00Z", "gameState": state,
                "gameOutcome": {"lastPeriodType": "REG"},
                "homeTeam": {"id": 1, "abbrev": "AAA", "score": hs}, "awayTeam": {"id": 2, "abbrev": "BBB", "score": as_}}

    week = {"gameWeek": [{"date": f"2025-11-0{i}", "games": [game(100 + i, f"2025-11-0{i}", "OFF", 3, 2)]} for i in range(1, 8)]}
    week["gameWeek"][-1]["games"].append(game(999, "2025-11-07", "FUT", 0, 0))
    week["gameWeek"][0]["games"].append({**game(555, "2025-11-01", "OFF", 1, 0), "gameType": 1})  # preseason

    class S:
        headers = {}

        def get(self, url, **kw):
            return _Resp(week)

    monkeypatch.setattr(nhl_api, "get_session", lambda: S())
    out = nhl_api.fetch_schedule_nhle("2025-11-01", "2025-11-07")
    games = [g for d in out["dates"] for g in d["games"]]
    ids = [g["gamePk"] for g in games]
    assert len(ids) == len(set(ids)) == 8
    assert 555 not in ids
    by_id = {g["gamePk"]: g for g in games}
    assert by_id[101]["teams"]["home"]["score"] == 3
    assert by_id[999]["teams"]["home"]["score"] is None  # future game: no fake 0-0 result


def test_simulate_bets_uses_real_prices():
    df = pd.DataFrame({"pred_home_win_prob": [0.7, 0.7], "home_win": [1, 0], "dec_home": [1.5, 1.5], "dec_away": [2.8, 2.8]})
    r = simulate_bets(df, min_edge=0.0)
    assert r["bets"] == 2
    assert r["units"] == pytest.approx(0.5 - 1.0)  # the old fixed-1.90 payout would have said +0.8


# ---------------- shot share / goalie features ----------------
from src.game_stats import add_shot_goalie_features


def synthetic_players(sched, seed=0):
    """Two goalies per team (G1 starts 70%), 18 skaters with ~30 combined SOG."""
    rng = np.random.default_rng(seed)
    gid = {t: (1000 + 10 * i, 1001 + 10 * i) for i, t in enumerate(TEAMS)}
    rows = []
    for r in sched.itertuples():
        for loc, team, opp_goals in (("home", r.home_team, r.away_score), ("away", r.away_team, r.home_score)):
            for k in range(18):
                rows.append({"playerId": 1 + k, "position": "C", "gameid": r.game_pk, "teamloc": loc,
                             "sog": rng.poisson(1.7), "starter": np.nan, "saves": np.nan, "shotsAgainst": np.nan})
            st = gid[team][0] if rng.random() < 0.7 else gid[team][1]
            for g in gid[team]:
                sa = 30.0 if g == st else 0.0
                rows.append({"playerId": g, "position": "G", "gameid": r.game_pk, "teamloc": loc, "sog": np.nan,
                             "starter": g == st, "saves": sa - (opp_goals if g == st else 0), "shotsAgainst": sa})
    return pd.DataFrame(rows), gid


def test_shot_and_goalie_features_are_prior_only():
    df = synthetic_schedule()
    pl, _ = synthetic_players(df)
    base = add_shot_goalie_features(build_features(df), pl).set_index("game_pk")
    pk = df.game_pk.iloc[300]
    pl2 = pl.copy()
    pl2.loc[(pl2.gameid == pk) & (pl2.position == "G"), "saves"] = 0.0     # goalie lets everything in
    pl2.loc[(pl2.gameid == pk) & (pl2.position != "G"), "sog"] = 99.0      # absurd shots
    alt = add_shot_goalie_features(build_features(df), pl2).set_index("game_pk")
    cols = ["shot_share_form_home", "shot_share_form_away", "goalie_gsaa_home", "goalie_gsaa_away"]
    pd.testing.assert_series_equal(base.loc[pk, cols], alt.loc[pk, cols])
    nxt = df[(df.home_team == df.set_index("game_pk").loc[pk, "home_team"]) & (df.game_pk > pk)].game_pk.iloc[0]
    assert base.loc[nxt, "shot_share_form_home"] != alt.loc[nxt, "shot_share_form_home"]  # but later games see it


def test_xg_share_is_prior_only():
    df = synthetic_schedule()
    pl, _ = synthetic_players(df)
    rng = np.random.default_rng(3)
    xg = pd.DataFrame({"gameid": df.game_pk, "xg_home": rng.uniform(1, 4, len(df)), "xg_away": rng.uniform(1, 4, len(df))})
    pk = df.game_pk.iloc[300]
    xg2 = xg.copy()
    xg2.loc[xg2.gameid == pk, ["xg_home", "xg_away"]] = [20.0, 0.1]
    a = add_shot_goalie_features(build_features(df), pl, team_xg=xg).set_index("game_pk")
    b = add_shot_goalie_features(build_features(df), pl, team_xg=xg2).set_index("game_pk")
    assert a.loc[pk, "xg_share_diff"] == b.loc[pk, "xg_share_diff"]
    assert a["xg_share_diff"].std() > 0
    nxt = df[(df.home_team == df.set_index("game_pk").loc[pk, "home_team"]) & (df.game_pk > pk)].game_pk.iloc[0]
    assert a.loc[nxt, "xg_share_form_home"] != b.loc[nxt, "xg_share_form_home"]


def test_unplayed_games_project_starters_and_accept_overrides():
    df = synthetic_schedule()
    last = df.game_pk.iloc[-1]
    pl, gid = synthetic_players(df.iloc[:-1])
    df.loc[df.index[-1], ["home_score", "away_score"]] = np.nan
    f = add_shot_goalie_features(build_features(df), pl).set_index("game_pk")
    home = f.loc[last, "home_team"]
    assert f.loc[last, "goalie_id_home"] in gid[home]
    assert f.loc[last, "goalie_known_home"] == 0
    backup = gid[home][1]
    g = add_shot_goalie_features(build_features(df), pl, starters={last: (backup, gid[f.loc[last, "away_team"]][0])})
    g = g.set_index("game_pk")
    assert g.loc[last, "goalie_id_home"] == backup and g.loc[last, "goalie_known_home"] == 1


# ---------------- ESPN probable starters ----------------
from src import starters as st_mod


def test_espn_probables_map_to_nhl_ids_and_override_one_side():
    espn = {"events": [{"competitions": [{"competitors": [
        {"homeAway": "home", "team": {"abbreviation": "NJ"},
         "probables": [{"name": "probableStartingGoalie", "athlete": {"displayName": "Jakub Dobeš"},
                        "status": {"name": "Confirmed"}}]},
        {"homeAway": "away", "team": {"abbreviation": "TB"}, "probables": []}]}]}]}

    class S:
        def get(self, url, **kw):
            return _Resp(espn if "espn" in url else {})

    pr = st_mod.fetch_espn_probables(pd.Timestamp("2026-11-28"), session=S())
    assert pr.iloc[0][["home_team", "away_team", "status"]].tolist() == ["NJD", "TBL", "Confirmed"]
    slate = pd.DataFrame({"game_pk": [7], "home_team": ["NJD"], "away_team": ["TBL"]})
    players = pd.DataFrame({"position": ["G", "G"], "gameid": [1, 2], "playerId": [111, 222],
                            "name.default": ["J. Dobes", "A. Vasilevskiy"]})
    starters, info = st_mod.resolve_starters(slate, pr, st_mod.goalie_directory(players), session=S())
    assert starters == {7: (111, None)}  # accent-insensitive, away side left to projection
    assert info.iloc[0]["goalie_id"] == 111
