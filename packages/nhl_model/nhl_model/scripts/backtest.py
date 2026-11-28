"""Walk-forward backtest on the repo's own data (latest/box), benchmarked against the betting market.

Each test season is predicted by a model trained only on earlier seasons. Reports log loss /
Brier / accuracy for: constant home rate, raw Elo, the moneyline model, and the de-vigged
DraftKings line (where odds exist), plus real-price betting ROI and totals/spread error.

Usage (from packages/nhl_model/nhl_model):
  python scripts/backtest.py                # test seasons 2023-2026, trained from 2013
  python scripts/backtest.py --seasons 2024
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate import american_to_decimal, calibration_table, devig_two_way, score, simulate_bets  # noqa: E402
from src.features import FEATURES, build_features  # noqa: E402
from src.game_stats import STAT_FEATURES, XG_FEATURES, add_shot_goalie_features, load_player_box, load_team_xg  # noqa: E402
from src.models import MoneylineModel, RegModel, TotalsModel  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
BOX = REPO / "latest" / "box"
warnings.filterwarnings("ignore", category=UserWarning)


def load_games(first=2013, last=2026) -> pd.DataFrame:
    frames = []
    for y in range(first, last + 1):
        f = BOX / f"{y}_box.csv"
        if not f.exists():
            continue
        b = pd.read_csv(f)
        frames.append(pd.DataFrame({
            "game_pk": b["gameid"], "season": y, "game_type": b["gameid"] // 10000 % 100,
            "game_date": pd.to_datetime(b["time_start"], utc=True),
            "home_team": b["tricode_for"], "away_team": b["tricode_against"],
            "home_score": b["metric_score_for"], "away_score": b["metric_score_against"],
        }))
    return pd.concat(frames, ignore_index=True)


def load_market() -> pd.DataFrame:
    """Two-way moneyline from the NHL partner odds feed (DraftKings)."""
    frames = []
    files = sorted(BOX.glob("*_odds.csv")) + sorted(BOX.glob("*_odds_US.csv"))  # US = DraftKings
    for f in files:
        o = pd.read_csv(f).rename(columns={"gameId": "game_pk", "gameid": "game_pk"})
        o = o[o["odds_description"] == "MONEY_LINE_2_WAY"]
        # The feed is scraped on a schedule, so some rows are in-game prices (56% of 2026-27 rows when
        # checked). Those "know" the score and would make the market look unbeatable. Keep pre-game only.
        if {"lastUpdatedUTC", "startTimeUTC"} <= set(o.columns):
            upd = pd.to_datetime(o["lastUpdatedUTC"], utc=True, errors="coerce")
            o = o[upd <= pd.to_datetime(o["startTimeUTC"], utc=True, errors="coerce")]
        frames.append(o[["game_pk", "home_odds_value", "away_odds_value"]])
    o = pd.concat(frames).drop_duplicates("game_pk", keep="last")
    o["dec_home"] = american_to_decimal(o["home_odds_value"])
    o["dec_away"] = american_to_decimal(o["away_odds_value"])
    o["p_market"], o["overround"] = devig_two_way(o["dec_home"], o["dec_away"])
    return o


def market_information_test(m: pd.DataFrame) -> str:
    """Fit logit(P) = a*logit(market) + b*logit(model) on the first half (by date), score the second.
    If the model has information the market lacks, b > 0 AND the stacked log loss beats the market."""
    from sklearn.linear_model import LogisticRegression

    m = m.sort_values("game_date")
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Z = np.c_[lg(m["p_market"]), lg(m["pred_home_win_prob"])]
    y = m["home_win"].to_numpy()
    h = len(m) // 2
    st = LogisticRegression(C=1e6).fit(Z[:h], y[:h])
    ll_stack = score(y[h:], st.predict_proba(Z[h:])[:, 1])["logloss"]
    ll_mkt = score(y[h:], m["p_market"].to_numpy()[h:])["logloss"]
    verdict = "EDGE (model adds information)" if ll_stack < ll_mkt - 0.002 else "NO EDGE (market already has it)"
    return (f"weights market={st.coef_[0][0]:.2f} model={st.coef_[0][1]:.2f}; held-out logloss "
            f"stacked={ll_stack:.4f} vs market={ll_mkt:.4f} (n={len(m) - h}) -> {verdict}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    ap.add_argument("--calibration", action="store_true")
    args = ap.parse_args(argv)

    df = build_features(load_games())
    df = add_shot_goalie_features(df, load_player_box(BOX), team_xg=load_team_xg(BOX))
    full = FEATURES + STAT_FEATURES
    withxg = full + XG_FEATURES
    df = df[df["home_score"].notna()].copy()
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df["total"] = df["home_score"] + df["away_score"]
    df["diff"] = df["home_score"] - df["away_score"]
    market = load_market()

    rows, bets, regs, stack = [], [], [], []
    for s in args.seasons:
        tr, te = df["season"] < s, df["season"] == s
        if not te.any():
            continue
        ml0 = MoneylineModel().fit(df.loc[tr, FEATURES], df.loc[tr, "home_win"])
        ml = MoneylineModel().fit(df.loc[tr, full], df.loc[tr, "home_win"])
        mlx = MoneylineModel().fit(df.loc[tr, withxg], df.loc[tr, "home_win"])
        t = df[te].copy()
        t["p_base"] = ml0.predict_proba(t[FEATURES])[:, 1]
        t["pred_home_win_prob"] = ml.predict_proba(t[full])[:, 1]
        t["p_xg"] = mlx.predict_proba(t[withxg])[:, 1]
        y = t["home_win"]
        rows += [{"season": s, "model": "constant home rate", **score(y, np.full(len(t), df.loc[tr, "home_win"].mean()))},
                 {"season": s, "model": "Elo only (no fit)", **score(y, t["elo_prob_home"])},
                 {"season": s, "model": "model: Elo+form", **score(y, t["p_base"])},
                 {"season": s, "model": "model: +shots+goalie", **score(y, t["pred_home_win_prob"])},
                 {"season": s, "model": "model: +shots+goalie+xG", **score(y, t["p_xg"])}]
        m = t.merge(market, on="game_pk")
        if len(m):
            rows += [{"season": s, "model": "MARKET (de-vigged)", **score(m["home_win"], m["p_market"])},
                     {"season": s, "model": "full model, market games", **score(m["home_win"], m["pred_home_win_prob"])}]
            stack.append(m)
            for edge in (0.02, 0.05):
                bets.append({"season": s, "min_edge": edge, **simulate_bets(m, min_edge=edge)})
        if args.calibration:
            print(f"\nCalibration {s}\n", calibration_table(y, t["pred_home_win_prob"]).round(3))

        for tgt, model in (("total", TotalsModel()), ("diff", RegModel())):
            model.fit(df.loc[tr, full], df.loc[tr, tgt])
            mse = float(((model.predict(t[full]) - t[tgt]) ** 2).mean())
            base = float(((df.loc[tr, tgt].mean() - t[tgt]) ** 2).mean())
            regs.append({"season": s, "target": tgt, "model_mse": mse, "constant_mse": base,
                         "skill": 1 - mse / base})

    pd.set_option("display.width", 140)
    print("\n== Moneyline (lower logloss/brier is better) ==")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    if bets:
        print("\n== Real-price flat betting where model EV > edge ==")
        print(pd.DataFrame(bets).round(4).to_string(index=False))
    print("\n== Totals / goal differential (skill > 0 means better than predicting the mean) ==")
    print(pd.DataFrame(regs).round(4).to_string(index=False))
    if stack:
        allm = pd.concat(stack)
        print("\n== Does the model add information beyond the market? (all market games) ==")
        print("shots+goalie:   ", market_information_test(allm))
        print("shots+goalie+xG:", market_information_test(allm.assign(pred_home_win_prob=allm["p_xg"])))


if __name__ == "__main__":
    main()
