"""Walk-forward backtest of the player prop projections (src/props.py).

Each test season is projected by models trained only on earlier seasons. Every stat is compared with a
naive projection, the player's shrunk recent per-game average (roughly where a prop line starts), given
its own fitted dispersion so the comparison is about the mean, not the tails.

Reported per stat and season:
  * mean log-likelihood per player-game (higher is better) and MAE, model vs naive;
  * at each prop line: log loss and Brier of P(over), model vs naive, and mean P(over) vs the actual rate.

There are no prop prices in the odds feed, so this says nothing about beating a sportsbook.
Writes props_card.json next to this package (read by the predictions page).

Usage (from packages/nhl_model/nhl_model):
  python scripts/props_backtest.py                 # test seasons 2023-2026, history from 2015
  python scripts/props_backtest.py --seasons 2025 --no-card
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
from src import props as PR  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
BOX = REPO / "latest" / "box"
CARD = Path(__file__).resolve().parents[1] / "props_card.json"
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _disp(y, mu):
    return float(max(0.0, np.mean((y - mu) ** 2 - mu) / np.mean(mu ** 2)))


def evaluate(train: pd.DataFrame, test: pd.DataFrame, stat: str) -> tuple[dict, list, pd.DataFrame]:
    tr, te = PR.training_rows(train, stat), PR.training_rows(test, stat)
    m = PR.make_model(stat).fit(tr, tr[stat])
    y = te[stat].to_numpy(float)
    mu = m.predict(te)
    base_col = "avg_saves" if stat == "saves" else f"avg_{stat}"
    b_tr = tr[base_col].clip(lower=1e-3).to_numpy()
    b_disp = _disp(tr[stat].to_numpy(float), b_tr)
    b = te[base_col].clip(lower=1e-3).to_numpy()
    summary = {
        "stat": stat, "n": int(len(te)), "actual_mean": float(y.mean()), "model_mean": float(mu.mean()),
        "model_loglik": float(m.logpmf(mu, y).mean()), "naive_loglik": float(PR.count_logpmf(y, b, b_disp).mean()),
        "model_mae": float(np.abs(y - mu).mean()), "naive_mae": float(np.abs(y - b).mean()),
        "dispersion": m.disp,
    }
    lines = []
    for L in PR.LINES[stat]:
        over = (y > L).astype(float)
        pm, pb = m.p_over(mu, L), PR.p_over(b, L, b_disp)
        lines.append({"stat": stat, "line": L, "n": int(len(y)), "actual_rate": float(over.mean()),
                      "model_p": float(pm.mean()), "model_logloss": _ll(over, pm), "naive_logloss": _ll(over, pb),
                      "model_brier": float(np.mean((pm - over) ** 2)), "naive_brier": float(np.mean((pb - over) ** 2))})
    main = PR.LINES[stat][len(PR.LINES[stat]) // 2]
    calib = pd.DataFrame({"p": m.p_over(mu, main), "y": (y > main).astype(float)})
    calib["bin"] = pd.cut(calib["p"], np.linspace(0, 1, 11), include_lowest=True)
    calib = calib.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    calib = calib.reset_index().assign(stat=stat, line=main, bin=lambda d: d["bin"].astype(str))
    return summary, lines, calib


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    ap.add_argument("--history-from", type=int, default=2015)
    ap.add_argument("--no-card", action="store_true")
    args = ap.parse_args(argv)

    print("Loading player box scores ...")
    f = PR.build_prop_features(PR.load_player_games(BOX, first=args.history_from))
    print(f"{len(f):,} player-games, seasons {f['season'].min()}-{f['season'].max()}")
    stats = PR.SKATER_STATS + ["saves"]
    summ, lines, calib = [], [], []
    for s in args.seasons:
        tr, te = f[f["season"] < s], f[f["season"] == s]
        if te.empty:
            continue
        for st in stats:
            a, b, c = evaluate(tr, te, st)
            summ.append({"season": s, **a})
            lines += [{"season": s, **x} for x in b]
            calib.append(c.assign(season=s))

    pd.set_option("display.width", 180)
    S, L = pd.DataFrame(summ), pd.DataFrame(lines)
    S["loglik_gain"] = S["model_loglik"] - S["naive_loglik"]
    L["logloss_gain"] = L["naive_logloss"] - L["model_logloss"]
    print("\n== Per player-game: log-likelihood (higher better) and MAE, model vs naive recent average ==")
    print(S.round(4).to_string(index=False))
    print("\n== P(over) at prop lines: log loss (lower better); logloss_gain > 0 means the model beats naive ==")
    print(L.round(4).to_string(index=False))
    C = pd.concat(calib)
    print("\n== Calibration at the middle line (all test seasons) ==")
    print(C.groupby(["stat", "line", "bin"], observed=True).apply(
        lambda d: pd.Series({"n": d["n"].sum(), "predicted": np.average(d["predicted"], weights=d["n"]),
                             "actual": np.average(d["actual"], weights=d["n"])}), include_groups=False
    ).round(3).to_string())

    if not args.no_card:
        card = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seasons": args.seasons, "history_from": args.history_from,
                "summary": S.to_dict("records"), "lines": L.to_dict("records")}
        CARD.write_text(json.dumps(card, indent=2, default=float))
        print(f"\nWrote {CARD}")


if __name__ == "__main__":
    main()
