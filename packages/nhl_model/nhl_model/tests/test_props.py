"""Player prop projections (src/props.py): leakage, lineups, count distributions, end-to-end."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src import props as PR

TEAMS = ["AAA", "BBB", "CCC", "DDD"]


def synthetic_players(n_rounds=60, seed=0, start="2024-10-10"):
    """Each round: AAA-BBB and CCC-DDD. 6 skaters (4 F, 2 D) + a starting goalie per team."""
    rng = np.random.default_rng(seed)
    rows, pk = [], 2024020001
    for r in range(n_rounds):
        order = rng.permutation(TEAMS)
        for h, a in ((order[0], order[1]), (order[2], order[3])):
            date = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=2 * r, hours=24)
            sog = {}
            for team, opp, loc in ((h, a, "home"), (a, h, "away")):
                tid = TEAMS.index(team)
                sog[team] = 0
                for k in range(6):
                    pos = "D" if k >= 4 else "C"
                    lam = 3.0 if k == 0 else 1.2
                    s = rng.poisson(lam)
                    sog[team] += s
                    g = rng.binomial(s, 0.1)
                    asst = rng.poisson(0.3)
                    rows.append({"playerId": 1000 * (tid + 1) + k, "position": pos, "name": f"P{tid}{k}",
                                 "gameid": pk, "teamloc": loc, "team": team, "opp": opp, "season": 2024,
                                 "game_type": 2, "game_date": date, "toi": 22.0 if k == 0 else 15.0, "sog": s,
                                 "goals": g, "assists": asst, "points": g + asst, "blockedShots": rng.poisson(1.0),
                                 "starter": False, "saves": np.nan, "shotsAgainst": np.nan})
            for team, opp, loc in ((h, a, "home"), (a, h, "away")):
                sa = sog[opp]
                rows.append({"playerId": 9000 + TEAMS.index(team), "position": "G", "name": f"G{team}",
                             "gameid": pk, "teamloc": loc, "team": team, "opp": opp, "season": 2024, "game_type": 2,
                             "game_date": date, "toi": 60.0, "sog": np.nan, "goals": np.nan, "assists": np.nan,
                             "points": np.nan, "blockedShots": np.nan, "starter": True,
                             "saves": sa - rng.binomial(sa, 0.1), "shotsAgainst": sa})
            pk += 1
    return pd.DataFrame(rows)


def feature_cols():
    return list(dict.fromkeys(PR.SKATER_BASE + PR.GOALIE_FEATURES + [PR.GOALIE_OFFSET]
                              + [f"log_r60_{s}" for s in PR.SKATER_STATS]))


def test_toi_minutes():
    out = PR.toi_minutes(pd.Series(["20:30", "00:00", "", None, "5:06"]))
    assert out.iloc[0] == pytest.approx(20.5) and out.iloc[1] == 0 and out.iloc[4] == pytest.approx(5.1)
    assert out.iloc[2:4].isna().all()


def test_features_do_not_use_the_rows_own_stats():
    p = synthetic_players()
    target = p.index[(p["gameid"] == p["gameid"].iloc[600]) & (p["position"] != "G")][0]
    a = PR.build_prop_features(p).set_index(["gameid", "playerId"])
    q = p.copy()
    q.loc[target, ["sog", "goals", "points", "blockedShots"]] += 7
    q.loc[target, "toi"] = 40.0
    b = PR.build_prop_features(q).set_index(["gameid", "playerId"])
    key = (p.at[target, "gameid"], p.at[target, "playerId"])
    cols = feature_cols()
    pd.testing.assert_series_equal(a.loc[key, cols], b.loc[key, cols])
    # ...but the player's later games do see it
    later = a.index[(a.index.get_level_values(1) == key[1]) & (a.index.get_level_values(0) > key[0])][0]
    assert b.loc[later, "log_r60_sog"] > a.loc[later, "log_r60_sog"]


def test_p_over_matches_poisson_and_nb():
    mu = np.array([0.5, 2.0, 25.0])
    assert np.allclose(PR.p_over(mu, 1.5), 1 - sps.poisson.cdf(1, mu))
    # over-dispersion fattens the upper tail at high lines
    assert PR.p_over(25.0, 32.5, disp=0.05) > PR.p_over(25.0, 32.5)
    p = [PR.p_over(2.0, L, 0.05) for L in (0.5, 1.5, 2.5, 3.5)]
    assert all(x > y for x, y in zip(p, p[1:]))


def test_offset_model_scales_with_exposure():
    rng = np.random.default_rng(1)
    n = 20000
    x = rng.normal(size=n)
    off = np.log(rng.choice([10.0, 30.0], size=n))
    y = rng.poisson(np.exp(off + 0.2 * x - 0.1))
    X = pd.DataFrame({"x": x, "off": off})
    m = PR.CountModel(["x"], offset="off").fit(X, y)
    ratio = m.predict(pd.DataFrame({"x": [0.0], "off": [np.log(30.0)]}))[0] / \
        m.predict(pd.DataFrame({"x": [0.0], "off": [np.log(10.0)]}))[0]
    assert ratio == pytest.approx(3.0, rel=1e-6)
    assert m.disp < 0.01  # Poisson data -> ~no extra dispersion


def test_slate_rows_lineup_trades_injuries_and_goalie_override():
    p = synthetic_players(n_rounds=10)
    last_aaa = p[p["team"] == "AAA"]["gameid"].max()
    # player 1001 is traded to BBB in BBB's final game, after AAA's final game, so he no longer counts for AAA
    traded = p[(p["playerId"] == 1001) & (p["gameid"] == last_aaa)].iloc[0].copy()
    bbb_last = p[p["team"] == "BBB"]["gameid"].max()
    traded.update({"team": "BBB", "gameid": bbb_last + 1000, "game_date": p["game_date"].max() + pd.Timedelta(hours=1)})
    p = pd.concat([p, pd.DataFrame([traded])], ignore_index=True).astype({"gameid": "int64", "playerId": "int64"})
    p["game_date"] = pd.to_datetime(p["game_date"], utc=True)
    slate = pd.DataFrame({"game_pk": [1], "game_date": [p["game_date"].max() + pd.Timedelta(days=1)],
                          "home_team": ["AAA"], "away_team": ["CCC"], "season": [2024],
                          "goalie_id_home": [4242], "goalie_id_away": [np.nan]})
    inj = pd.DataFrame({"team": ["AAA", "AAA"], "player": ["P02 Out", "P03 Day"],
                        "status": ["Out", "Day-To-Day"]})
    p.loc[p["playerId"] == 1002, "name"] = "P. Out"
    p.loc[p["playerId"] == 1003, "name"] = "P. Day"
    inj["player"] = ["Pat Out", "Pat Day"]
    r = PR.slate_rows(p, slate, inj)
    aaa = r[r["team"] == "AAA"]
    assert 1001 not in set(aaa["playerId"])                    # traded away
    assert 1002 not in set(aaa["playerId"])                    # Out
    assert aaa.loc[aaa["playerId"] == 1003, "injury_status"].iloc[0] == "Day-To-Day"
    assert set(aaa.loc[aaa["position"] == "G", "playerId"]) == {4242}   # confirmed starter wins
    ccc = r[r["team"] == "CCC"]
    assert set(ccc.loc[ccc["position"] == "G", "playerId"]) == {9002}   # falls back to last starter
    assert (ccc["position"] != "G").sum() == 6


def test_predict_props_end_to_end_and_cutoff():
    p = synthetic_players()
    cut = p["game_date"].sort_values().iloc[len(p) // 2]
    slate = pd.DataFrame({"game_pk": [77], "game_date": [cut], "home_team": ["AAA"], "away_team": ["BBB"],
                          "season": [2024]})
    out = PR.predict_props(p, slate)
    assert set(out["team"]) == {"AAA", "BBB"} and len(out) == 14
    sk, g = out[out["position"] != "G"], out[out["position"] == "G"]
    assert sk["sog_mean"].between(0.2, 6).all() and g["saves_mean"].between(5, 40).all()
    assert (sk["p_sog_o1.5"] >= sk["p_sog_o2.5"]).all()
    # the high-volume shooter (k=0) projects above his teammates
    top = sk.loc[sk.groupby("team")["sog_mean"].idxmax(), "playerId"] % 1000
    assert (top == 0).all()
    # games after the slate's first puck drop are ignored
    assert out.equals(PR.predict_props(p.assign(sog=np.where(p["game_date"] > cut, 50, p["sog"])), slate))
