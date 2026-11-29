"""Walk-forward backtest on the repo's own data (latest/box), benchmarked against the betting market.

Each test season is predicted by a model trained only on earlier seasons. Reports log loss /
Brier / accuracy for: constant home rate, raw Elo, the moneyline model, and the de-vigged
DraftKings line (pre-game prices only), plus:
  * what happens when the model and the market disagree (who is closer to the result)
  * a stacking test: does the model add anything the market lacks?
  * the market/model blend weight the predictions page uses
  * totals: model P(over) at the market's O/U line vs the market's own P(over)
  * real-price betting ROI (for reference; within noise so far)

Writes model_card.json next to this package (read by the Streamlit predictions page), so the page
never quotes stale numbers.

Usage (from packages/nhl_model/nhl_model):
  python scripts/backtest.py                # test seasons 2023-2026, trained from 2013
  python scripts/backtest.py --seasons 2024 --no-card
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_box_games  # noqa: E402
from src.evaluate import calibration_table, score, simulate_bets  # noqa: E402
from src.features import FEATURES, TOTALS_EXTRA, build_features  # noqa: E402
from src.game_stats import STAT_FEATURES, XG_FEATURES, add_shot_goalie_features, load_player_box, load_team_xg  # noqa: E402
from src.market import load_market as _load_market  # noqa: E402
from src.models import MoneylineModel, OverModel, RegModel, TotalsModel  # noqa: E402
from src import picks as P  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
BOX = REPO / "latest" / "box"
CARD = Path(__file__).resolve().parents[1] / "model_card.json"
# Walk-forward pre-game predictions per game (read by the recaps page and Zamboni for dates before live logging)
PREGAME = Path(__file__).resolve().parents[1] / "backtest_predictions.csv"
GAP_BINS = [-1, -0.08, -0.04, 0.04, 0.08, 1]
warnings.filterwarnings("ignore", category=UserWarning)


def load_games(first=2013, last=2026) -> pd.DataFrame:
    return load_box_games(BOX, first, last)


def load_market() -> pd.DataFrame:
    """Pre-game DraftKings market per game (moneyline, O/U line, puck line). See src/market.py."""
    return _load_market(BOX, "US")


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(p_market, p_model, w):
    """Logit-space blend: w = weight on the model (0 = market only)."""
    return 1 / (1 + np.exp(-((1 - w) * _logit(p_market) + w * _logit(p_model))))


def market_information_test(m: pd.DataFrame) -> dict:
    """Fit logit(P) = a*logit(market) + b*logit(model) on the first half (by date), score the second.
    If the model has information the market lacks, b > 0 AND the stacked log loss beats the market."""
    from sklearn.linear_model import LogisticRegression

    m = m.sort_values("game_date")
    Z = np.c_[_logit(m["p_market"]), _logit(m["pred_home_win_prob"])]
    y = m["home_win"].to_numpy()
    h = len(m) // 2
    st = LogisticRegression(C=1e6).fit(Z[:h], y[:h])
    ll_stack = score(y[h:], st.predict_proba(Z[h:])[:, 1])["logloss"]
    ll_mkt = score(y[h:], m["p_market"].to_numpy()[h:])["logloss"]
    edge = ll_stack < ll_mkt - 0.002
    return {"w_market": float(st.coef_[0][0]), "w_model": float(st.coef_[0][1]), "n_holdout": int(len(m) - h),
            "logloss_stacked": float(ll_stack), "logloss_market": float(ll_mkt), "edge": bool(edge),
            "verdict": "EDGE (model adds information)" if edge else "NO EDGE (market already has it)"}


def fit_blend_weight(m: pd.DataFrame) -> float:
    """Model weight in the logit blend that minimises log loss on these games (grid 0..0.5)."""
    grid = np.round(np.arange(0, 0.51, 0.05), 2)
    lls = [score(m["home_win"], blend(m["p_market"], m["pred_home_win_prob"], w))["logloss"] for w in grid]
    return float(grid[int(np.argmin(lls))])


def disagreement_table(m: pd.DataFrame) -> pd.DataFrame:
    m = m.assign(gap=m["pred_home_win_prob"] - m["p_market"])
    m["bucket"] = pd.cut(m["gap"], GAP_BINS)
    g = m.groupby("bucket", observed=True).agg(n=("gap", "size"), model=("pred_home_win_prob", "mean"),
                                               market=("p_market", "mean"), actual=("home_win", "mean"))
    g["closer"] = np.where((g["actual"] - g["model"]).abs() < (g["actual"] - g["market"]).abs(), "model", "market")
    g.index = ["model >=8 pts below", "model 4-8 below", "within 4", "model 4-8 above", "model >=8 pts above"][:len(g)] \
        if len(g) == 5 else g.index.astype(str)
    return g


def _totals_as_blend(t: pd.DataFrame) -> pd.DataFrame:
    """Totals rows in the column names fit_blend_weight expects (outcome = over)."""
    return pd.DataFrame({"home_win": t["over"].to_numpy(), "p_market": t["p_over_market"].to_numpy(),
                         "pred_home_win_prob": t["p_over_model"].to_numpy()})


def pick_rule_history(ml: pd.DataFrame, tot: pd.DataFrame | None, min_ev: float = P.MIN_EV,
                      flag_gap: float = P.FLAG_GAP) -> pd.DataFrame:
    """Replay src/picks.py on past market games. For season s the blend weights are fit on seasons < s,
    so the rule never sees its own test season. Moneyline and totals are reported separately."""
    out = []
    for s in sorted(ml["season"].unique())[1:]:
        prev = ml[ml["season"] < s]
        w_ml = fit_blend_weight(prev)
        g = ml[ml["season"] == s].rename(columns={"p_market": "market_home", "home_odds_value": "dk_home",
                                                   "away_odds_value": "dk_away"})
        cols = ["game_pk", "home_team", "away_team", "pred_home_win_prob", "market_home", "dk_home", "dk_away",
                "home_win", "total"]
        g = g[cols]
        w_tot = 0.0
        if tot is not None and (tot["season"] == s).any():
            tp = tot[tot["season"] < s]
            if len(tp):
                w_tot = fit_blend_weight(_totals_as_blend(tp))
            g = g.merge(tot.loc[tot["season"] == s, ["game_pk", "ou_line", "p_over_market", "p_over_model",
                                                     "over_odds", "under_odds"]], on="game_pk", how="left")
        c = P.candidates(g, w_ml, w_tot, min_ev=min_ev, flag_gap=flag_gap)
        best = c[c["qualifies"]].sort_values("ev", ascending=False).drop_duplicates("game_pk")
        best = best.merge(g[["game_pk", "home_team", "home_win", "total"]], on="game_pk")
        line = pd.to_numeric(best["pick"].str.split().str[-1], errors="coerce")
        won = np.select([best["pick"] == best["home_team"] + " ML", best["pick"].str.endswith(" ML"),
                         best["pick"].str.startswith("Over")],
                        [best["home_win"] == 1, best["home_win"] == 0,
                         best["total"] > line],
                        best["total"] < line)
        best["pnl"] = np.where(won, best["decimal"] - 1, -1.0)
        for mk in ("Moneyline", "Total"):
            b = best[best["market"] == mk]
            n = len(b)
            out.append({"season": int(s), "market": mk, "news_filter": flag_gap < 1, "w_model": w_ml if mk == "Moneyline" else w_tot,
                        "games": int(g["game_pk"].nunique()), "bets": n,
                        "bets_per_100_games": 100 * n / max(g["game_pk"].nunique(), 1),
                        "roi": float(b["pnl"].mean()) if n else float("nan"),
                        "roi_se": float(b["pnl"].std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")})
    return pd.DataFrame(out)


def write_pregame(pregame, market, tstack) -> None:
    """One row per backtested game: the walk-forward model probability (trained on earlier seasons only),
    the de-vigged pre-game market and, where the O/U line is known, the model's P(over) at that line."""
    if not pregame:
        return
    out = pd.concat(pregame, ignore_index=True)
    mk = market[[c for c in ("game_pk", "p_market", "home_odds_value", "away_odds_value", "ou_line",
                             "p_over_market") if c in market]]
    out = out.merge(mk, on="game_pk", how="left")
    if tstack:
        out = out.merge(pd.concat(tstack)[["game_pk", "p_over_model"]].drop_duplicates("game_pk"), on="game_pk",
                        how="left")
    out = out.rename(columns={"pred_home_win_prob": "p_model", "pred_total": "pred_total_goals",
                              "p_market": "market_home", "home_odds_value": "dk_home", "away_odds_value": "dk_away"})
    out["game_date"] = pd.to_datetime(out["game_date"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    num = out.select_dtypes("float").columns
    out[num] = out[num].round(5)
    out.to_csv(PREGAME, index=False)
    print(f"Wrote {PREGAME} ({len(out):,} games)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--no-card", action="store_true", help="don't write model_card.json")
    args = ap.parse_args(argv)

    df = build_features(load_games())
    df = add_shot_goalie_features(df, load_player_box(BOX), team_xg=load_team_xg(BOX))
    full = FEATURES + STAT_FEATURES
    withxg = full + XG_FEATURES
    totf = full + TOTALS_EXTRA
    df = df[df["home_score"].notna()].copy()
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df["total"] = df["home_score"] + df["away_score"]
    df["diff"] = df["home_score"] - df["away_score"]
    market = load_market()

    rows, bets, regs, stack, totals, coverage, tstack, slates, pregame = [], [], [], [], [], [], [], [], []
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

        tot = TotalsModel().fit(df.loc[tr, totf], df.loc[tr, "total"])
        t["pred_total"] = tot.predict(t[totf])
        over_model = OverModel().fit(df.loc[tr, totf], df.loc[tr, "total"])
        m = t.merge(market, on="game_pk")
        pregame.append(t[["game_pk", "season", "game_date", "home_team", "away_team", "pred_home_win_prob",
                          "pred_total"]])
        mml = m.dropna(subset=["p_market"])
        coverage.append({"season": s, "games": int(len(t)), "with_pregame_line": int(len(mml))})
        if len(mml):
            rows += [{"season": s, "model": "MARKET (de-vigged)", **score(mml["home_win"], mml["p_market"])},
                     {"season": s, "model": "full model, market games", **score(mml["home_win"], mml["pred_home_win_prob"])}]
            stack.append(mml)
            slates.append(mml)
            for edge in (0.02, 0.05):
                bets.append({"season": s, "min_edge": edge, **simulate_bets(mml, min_edge=edge)})
        if "ou_line" in m:
            mo = m.dropna(subset=["ou_line", "p_over_market"])
            mo = mo[mo["ou_line"].between(4.5, 7.5)]  # pre-game NHL totals; guards against stray alt lines
            if len(mo):
                over = (mo["total"] > mo["ou_line"]).astype(int)
                p_model = over_model.predict_over(mo[totf], mo["ou_line"].to_numpy())
                tstack.append(mo.assign(over=over.to_numpy(), p_over_model=p_model))
                totals.append({"season": s, "n": int(len(mo)), "over_rate": float(over.mean()),
                               "model_logloss": score(over, p_model)["logloss"],
                               "market_logloss": score(over, mo["p_over_market"])["logloss"],
                               "model_mean_total": float(mo["pred_total"].mean()),
                               "market_mean_line": float(mo["ou_line"].mean()),
                               "actual_mean_total": float(mo["total"].mean())})
        if args.calibration:
            print(f"\nCalibration {s}\n", calibration_table(y, t["pred_home_win_prob"]).round(3))

        for tgt, model, f in (("total", TotalsModel(), totf), ("diff", RegModel(), full)):
            model.fit(df.loc[tr, f], df.loc[tr, tgt])
            mse = float(((model.predict(t[f]) - t[tgt]) ** 2).mean())
            base = float(((df.loc[tr, tgt].mean() - t[tgt]) ** 2).mean())
            regs.append({"season": s, "target": tgt, "model_mse": mse, "constant_mse": base,
                         "skill": 1 - mse / base})

    pd.set_option("display.width", 160)
    res = pd.DataFrame(rows)
    print("\n== Moneyline (lower logloss/brier is better) ==")
    print(res.round(4).to_string(index=False))
    print("\n== Pre-game line coverage ==")
    print(pd.DataFrame(coverage).to_string(index=False))
    if bets:
        print("\n== Real-price flat betting where model EV > edge (noise unless hundreds of bets) ==")
        print(pd.DataFrame(bets).round(4).to_string(index=False))
    print("\n== Totals / goal differential (skill > 0 means better than predicting the mean) ==")
    print(pd.DataFrame(regs).round(4).to_string(index=False))
    if totals:
        print("\n== Totals vs the market's O/U line: P(over) log loss (lower is better) ==")
        print(pd.DataFrame(totals).round(4).to_string(index=False))

    card = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seasons": args.seasons}
    if stack:
        allm = pd.concat(stack)
        info = market_information_test(allm)
        print("\n== Does the model add information beyond the market? (all market games) ==")
        print("shots+goalie:   ", info["verdict"], {k: round(v, 4) for k, v in info.items() if isinstance(v, float)})
        print("shots+goalie+xG:", market_information_test(allm.assign(pred_home_win_prob=allm["p_xg"]))["verdict"])
        dis = disagreement_table(allm)
        print("\n== When the model disagrees with the market, who is closer to the result? ==")
        print(dis.round(3).to_string())
        last = max(allm["season"])
        fit_on = allm[allm["season"] < last] if (allm["season"] < last).any() else allm
        w = fit_blend_weight(fit_on)
        hold = allm[allm["season"] == last]
        print(f"\nBlend weight on model (fit on seasons < {last}): {w}; {last} held-out log loss "
              f"blend={score(hold['home_win'], blend(hold['p_market'], hold['pred_home_win_prob'], w))['logloss']:.4f} "
              f"market={score(hold['home_win'], hold['p_market'])['logloss']:.4f}")
        per_season = {}
        for s in sorted(allm["season"].unique()):
            a = allm[allm["season"] == s]
            per_season[str(s)] = {"n": int(len(a)), "model_logloss": score(a["home_win"], a["pred_home_win_prob"])["logloss"],
                                  "market_logloss": score(a["home_win"], a["p_market"])["logloss"]}
        w_tot = 0.0
        if tstack:
            tall = pd.concat(tstack)
            tfit = tall[tall["season"] < last] if (tall["season"] < last).any() else tall
            w_tot = fit_blend_weight(_totals_as_blend(tfit))
            print(f"Totals blend weight on model (fit on seasons < {last}): {w_tot}")
        rule = pick_rule_history(pd.concat(slates), pd.concat(tstack) if tstack else None)
        rule = pd.concat([rule, pick_rule_history(pd.concat(slates), pd.concat(tstack) if tstack else None,
                                                  flag_gap=1.0)], ignore_index=True)  # sensitivity: no news filter
        if len(rule):
            print("\n== Top-picks rule replayed walk-forward (blend weights fit on earlier seasons only) ==")
            print(rule.round(4).to_string(index=False))
        card.update({"blend_weight_totals": w_tot, "pick_rule": rule.to_dict("records")})
        card.update({"market_games": per_season, "coverage": coverage, "stacking": info, "blend_weight_model": w,
                     "disagreement": dis.reset_index(names="bucket").to_dict("records"),
                     "totals_vs_market": totals, "betting": bets})
    if not args.no_card:
        CARD.write_text(json.dumps(card, indent=2, default=float))
        write_pregame(pregame, market, tstack)
        print(f"\nWrote {CARD}")


if __name__ == "__main__":
    main()
