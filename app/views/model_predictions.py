"""Model predictions: the packages/nhl_model slate output, with starting goalies and the market line.

Reads outputs/predictions_<YYYY-MM-DD>.csv (written by predict_tomorrow.py / run_local.ps1) and,
when available, the DraftKings 2-way moneyline from latest/box/<season>_odds_US.csv.
"""
import glob
import os
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT_DIR = os.path.join(ROOT, "outputs")
PREDICT = os.path.join(ROOT, "packages", "nhl_model", "nhl_model", "scripts", "predict_tomorrow.py")


def _american_to_decimal(a):
    a = pd.to_numeric(a, errors="coerce")
    return np.where(a > 0, 1 + a / 100.0, 1 + 100.0 / a.abs())


@st.cache_data(ttl=300)
def load_market(season: int) -> pd.DataFrame:
    f = os.path.join(ROOT, "latest", "box", f"{season}_odds_US.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    o = pd.read_csv(f)
    o = o[o["odds_description"] == "MONEY_LINE_2_WAY"].copy()
    if {"lastUpdatedUTC", "startTimeUTC"} <= set(o.columns):  # pre-game prices only
        o = o[pd.to_datetime(o["lastUpdatedUTC"], utc=True, errors="coerce")
              <= pd.to_datetime(o["startTimeUTC"], utc=True, errors="coerce")]
    ih, ia = 1 / _american_to_decimal(o["home_odds_value"]), 1 / _american_to_decimal(o["away_odds_value"])
    o["market_home"] = ih / (ih + ia)
    o["dk_home"], o["dk_away"] = o["home_odds_value"], o["away_odds_value"]
    return o.rename(columns={"gameid": "game_pk"})[["game_pk", "market_home", "dk_home", "dk_away"]]


def run_predictions(day: str) -> str:
    out = os.path.join(OUT_DIR, f"predictions_{day}.csv")
    r = subprocess.run([sys.executable, PREDICT, "--date", day, "--out", out], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    return (r.stdout[-1500:] + ("\n" + r.stderr[-1500:] if r.returncode else "")).strip()


st.title("Model Predictions")
today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
files = sorted(glob.glob(os.path.join(OUT_DIR, "predictions_*.csv")), reverse=True)
dates = [os.path.basename(f)[12:22] for f in files]

c1, c2 = st.columns([3, 1])
with c2:
    if st.button(f"Run for {today}", use_container_width=True,
                 help="Fetches the schedule and ESPN probable goalies, retrains, and predicts today's slate (~1-2 min)"):
        with st.spinner("Predicting..."):
            log = run_predictions(today)
        st.code(log or "done", language="text")
        st.rerun()
with c1:
    if not dates:
        st.info("No predictions yet. Click **Run** or run `run_local.ps1`.")
        st.stop()
    day = st.selectbox("Slate", dates, index=0)

df = pd.read_csv(os.path.join(OUT_DIR, f"predictions_{day}.csv"))
season = int(day[:4]) if int(day[5:7]) >= 8 else int(day[:4]) - 1
df = df.merge(load_market(season), on="game_pk", how="left")


def _goalie(r, side):
    name = r.get(f"goalie_name_{side}")
    src = r.get(f"goalie_source_{side}", "")
    if not isinstance(name, str) or not name:
        name = "projected" if src == "projected" else "?"
    return f"{name} ({src})" if src and src not in ("projected",) else name


rows = []
for _, r in df.iterrows():
    rows.append({
        "Matchup": f"{r['away_team']} @ {r['home_team']}",
        "Home win %": round(100 * r["pred_home_win_prob"], 1),
        "Market home %": round(100 * r["market_home"], 1) if pd.notna(r.get("market_home")) else None,
        "Model − market": round(100 * (r["pred_home_win_prob"] - r["market_home"]), 1) if pd.notna(r.get("market_home")) else None,
        "DK home / away": f"{int(r['dk_home']):+d} / {int(r['dk_away']):+d}" if pd.notna(r.get("dk_home")) else "",
        "Proj. total": round(r["pred_total_goals"], 2),
        "Proj. margin (home)": round(r["pred_goal_diff"], 2),
        "Home goalie": _goalie(r, "home"),
        "Away goalie": _goalie(r, "away"),
        "Final": bool(r.get("already_final", False)),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption(f"{len(df)} games · trained on {int(df['n_train_games'].iloc[0]):,} completed games · "
           "goalies: Confirmed / Expected from ESPN, otherwise projected from recent usage")

st.warning(
    "**Read this as a second opinion, not a betting signal.** In walk-forward backtests the model is close to "
    "the de-vigged pre-game DraftKings line (log loss 0.658 vs 0.655 in 2024-25, 0.688 vs 0.682 in 2025-26) "
    "but a stacking test shows no information beyond the market, and flat-betting results are within noise. "
    "Large 'Model − market' gaps usually mean the model is missing news (injuries, goalie changes), not an edge. "
    "Run late in the day so more starters are Confirmed."
)
