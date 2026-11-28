"""Model predictions: the packages/nhl_model slate output, anchored to the betting market.

Reads outputs/predictions_<YYYY-MM-DD>.csv (written by predict_tomorrow.py / run_local.ps1). Newer files
carry the DraftKings line captured when the prediction ran; older ones fall back to
latest/box/<season>_odds_US.csv. Backtest numbers come from packages/nhl_model/nhl_model/model_card.json,
which scripts/backtest.py rewrites, so nothing quoted here goes stale.

The headline number is the market-anchored blend, not the raw model: in walk-forward tests the model
adds little or nothing beyond the de-vigged market, and its large disagreements are mostly noise.
"""
import glob
import importlib.util
import json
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
PKG = os.path.join(ROOT, "packages", "nhl_model", "nhl_model")
PREDICT = os.path.join(PKG, "scripts", "predict_tomorrow.py")
CARD = os.path.join(PKG, "model_card.json")
BOX = os.path.join(ROOT, "latest", "box")
LOG = os.path.join(OUT_DIR, "prediction_log.csv")
FLAG_GAP = 0.08  # model-vs-market gaps this large have historically been mostly noise / missing news


def _model_pkg():
    """packages/nhl_model/nhl_model/src under a private name (the repo root also has a src/ directory)."""
    name = "nhl_model_src"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(PKG, "src", "__init__.py"),
                                                      submodule_search_locations=[os.path.join(PKG, "src")])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return name


def _import(sub):
    return importlib.import_module(f"{_model_pkg()}.{sub}")


@st.cache_data(ttl=300)
def load_market(season: int) -> pd.DataFrame:
    m = _import("market").load_market(BOX, "US", seasons=[season])
    if m.empty:
        return m
    return m.rename(columns={"p_market": "market_home", "home_odds_value": "dk_home", "away_odds_value": "dk_away"})


@st.cache_data(ttl=1800)
def load_injuries() -> pd.DataFrame:
    try:
        return _import("injuries").fetch_injuries()
    except Exception:
        return pd.DataFrame()


def load_card() -> dict:
    try:
        with open(CARD) as f:
            return json.load(f)
    except Exception:
        return {}


def run_predictions(day: str) -> str:
    out = os.path.join(OUT_DIR, f"predictions_{day}.csv")
    r = subprocess.run([sys.executable, PREDICT, "--date", day, "--out", out], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    return (r.stdout[-1500:] + ("\n" + r.stderr[-1500:] if r.returncode else "")).strip()


def _blend(p_market, p_model, w):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-((1 - w) * lg(p_market) + w * lg(p_model))))


def _goalie(r, side):
    name = r.get(f"goalie_name_{side}")
    src = r.get(f"goalie_source_{side}", "")
    if not isinstance(name, str) or not name:
        name = "projected" if src == "projected" else "?"
    return f"{name} ({src})" if src and src not in ("projected",) else name


def _pct(x):
    return round(100 * x, 1) if pd.notna(x) else None


def _american(x):
    return f"{int(x):+d}" if pd.notna(x) else ""


st.title("Model Predictions")
card = load_card()
w_model = float(card.get("blend_weight_model", 0.1))
today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
files = sorted(glob.glob(os.path.join(OUT_DIR, "predictions_*.csv")), reverse=True)
dates = [os.path.basename(f)[12:22] for f in files]

c1, c2 = st.columns([3, 1])
with c2:
    if st.button(f"Run for {today}", width="stretch",
                 help="Fetches the schedule, ESPN probable goalies and the current DraftKings line, "
                      "retrains, and predicts today's slate (~1 min)"):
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
market_src = "captured when the prediction ran"
if "market_home" not in df or df["market_home"].isna().all():
    # older prediction files: use the stored pre-game line from the odds feed
    df = df.drop(columns=[c for c in ("market_home", "dk_home", "dk_away", "ou_line", "odds_updated_utc",
                                      "p_over_market") if c in df])
    mk = load_market(season)
    if len(mk):
        df = df.merge(mk[[c for c in ("game_pk", "market_home", "dk_home", "dk_away", "ou_line", "p_over_market",
                                      "odds_updated_utc") if c in mk]], on="game_pk", how="left")
    market_src = "latest stored pre-game line (latest/box odds feed)"
for c in ("market_home", "dk_home", "dk_away", "ou_line", "odds_updated_utc", "p_over_market"):
    if c not in df:
        df[c] = np.nan
if "pred_home_win_prob_blend" not in df or df["pred_home_win_prob_blend"].isna().all():
    df["pred_home_win_prob_blend"] = np.where(df["market_home"].notna(),
                                              _blend(df["market_home"], df["pred_home_win_prob"], w_model), np.nan)
if "p_over_model" not in df or df["p_over_model"].isna().all():
    try:
        po = _import("market").poisson_over_prob(df["pred_total_goals"], df["ou_line"].fillna(6.5))
        df["p_over_model"] = np.where(df["ou_line"].notna(), po, np.nan)
    except Exception:
        df["p_over_model"] = np.nan
df["gap"] = df["pred_home_win_prob"] - df["market_home"]

rows = []
for _, r in df.iterrows():
    gap = r["gap"]
    rows.append({
        "Matchup": f"{r['away_team']} @ {r['home_team']}",
        "Home win % (blend)": _pct(r["pred_home_win_prob_blend"]),
        "Market home %": _pct(r["market_home"]),
        "Model home %": _pct(r["pred_home_win_prob"]),
        "Model − market": _pct(gap),
        "Check": "⚠ check news" if pd.notna(gap) and abs(gap) >= FLAG_GAP else "",
        "DK home / away": f"{_american(r['dk_home'])} / {_american(r['dk_away'])}" if pd.notna(r["dk_home"]) else "",
        "O/U line": r["ou_line"] if pd.notna(r["ou_line"]) else None,
        "Model total": round(r["pred_total_goals"], 2),
        "Over % market / model": (f"{_pct(r['p_over_market'])} / {_pct(r['p_over_model'])}"
                                  if pd.notna(r["p_over_market"]) else ""),
        "Over: model − market": (_pct(r["p_over_model"] - r["p_over_market"])
                                 if pd.notna(r["p_over_market"]) and pd.notna(r["p_over_model"]) else None),
        "Home goalie": _goalie(r, "home"),
        "Away goalie": _goalie(r, "away"),
        "Final": bool(r.get("already_final", False)),
    })

EDGE_COLS = ["Model − market", "Over: model − market"]


def _edge_color(v):
    """Green when the model rates the home team / the over higher than the market, red when lower.
    Shading grows with the gap; gaps under 1 point are left plain (noise)."""
    if v is None or pd.isna(v) or abs(v) < 1:
        return ""
    alpha = 0.15 + 0.5 * min(abs(v), 10) / 10
    rgb = "34, 197, 94" if v > 0 else "239, 68, 68"
    return f"background-color: rgba({rgb}, {alpha:.2f})"


table = pd.DataFrame(rows)
styled = (table.style
          .map(_edge_color, subset=EDGE_COLS)
          .format({"Home win % (blend)": "{:.1f}", "Market home %": "{:.1f}", "Model home %": "{:.1f}",
                   "Model − market": "{:+.1f}", "Over: model − market": "{:+.1f}", "O/U line": "{:.1f}",
                   "Model total": "{:.2f}"}, na_rep=""))
st.dataframe(styled, hide_index=True, width="stretch")
st.caption("🟩 model rates the home team (or the over) higher than the market · 🟥 lower (i.e. it favours the "
           "away team / the under) · darker = bigger gap. Colour shows disagreement, not expected profit: "
           "the backtest found no edge, and ⚠ gaps of 8+ points are usually missing news.")
upd = df["odds_updated_utc"].dropna()
st.caption(
    f"{len(df)} games · trained on {int(df['n_train_games'].iloc[0]):,} completed games · "
    f"market: DraftKings, de-vigged, {market_src}"
    + (f" (updated {upd.iloc[0]})" if len(upd) else " (no line found)")
    + f" · blend = market with {w_model:.0%} weight on the model (log-odds), fitted by the backtest · "
    "goalies: Confirmed / Expected from ESPN, otherwise projected from recent usage"
)

stk = card.get("stacking", {})
dis = {d["bucket"]: d for d in card.get("disagreement", [])}
big = [dis[k] for k in ("model >=8 pts below", "model >=8 pts above") if k in dis]
msg = ("**Use the blend or the market price, not the raw model.** "
       + (f"In walk-forward backtests a stacking test finds {'an edge' if stk.get('edge') else 'no information beyond the market'} "
          f"(held-out log loss {stk['logloss_stacked']:.3f} with the model vs {stk['logloss_market']:.3f} market only). "
          if stk else "")
       + ("When the model and market differ by 8+ points: "
          + "; ".join(f"model {100 * b['model']:.0f}%, market {100 * b['market']:.0f}%, actual {100 * b['actual']:.0f}% "
                      f"(n={b['n']})" for b in big) + ". "
          if big else "")
       + "A ⚠ gap usually means the model is missing news (injuries, goalie changes, lineup), not an edge. "
       "Run late in the day so more starters are Confirmed and the line is closer to closing.")
st.warning(msg)

flagged = df[df["gap"].abs() >= FLAG_GAP]
inj = load_injuries()
with st.expander(f"Injury report{' for ⚠ games' if len(flagged) else ''} (ESPN)", expanded=bool(len(flagged))):
    teams = sorted(set(flagged["home_team"]) | set(flagged["away_team"])) if len(flagged) else \
        sorted(set(df["home_team"]) | set(df["away_team"]))
    if inj.empty:
        st.write("Injury list unavailable.")
    else:
        show = inj[inj["team"].isin(teams)][["team", "player", "position", "status", "injury", "return_date", "comment"]].copy()
        show["comment"] = show["comment"].fillna("").str.slice(0, 140)
        if show.empty:
            st.write("No listed injuries for these teams.")
        else:
            st.dataframe(show.sort_values(["team", "status"]), hide_index=True, width="stretch")
        st.caption("The model does not use injuries. Players already out for weeks are partly reflected in "
                   "recent team form; new absences are not.")

with st.expander("How good is the model? (walk-forward backtest)"):
    if not card:
        st.write("Run `python scripts/backtest.py` from packages/nhl_model/nhl_model to generate model_card.json.")
    else:
        mg = card.get("market_games", {})
        cov = {str(c["season"]): c for c in card.get("coverage", [])}
        if mg:
            st.markdown("**Moneyline log loss on games with a pre-game line** (lower is better)")
            st.dataframe(pd.DataFrame([{
                "Season": f"{s}-{str(int(s) + 1)[2:]}", "Games": v["n"],
                "Coverage": f"{v['n'] / cov[s]['games']:.0%}" if s in cov and cov[s]["games"] else "",
                "Model": round(v["model_logloss"], 4), "Market": round(v["market_logloss"], 4)}
                for s, v in mg.items()]), hide_index=True)
            st.caption("Seasons with low coverage (many games had only in-game odds) are not reliable comparisons.")
        if dis:
            st.markdown("**When the model disagrees with the market**")
            st.dataframe(pd.DataFrame(card["disagreement"]).round(3), hide_index=True)
        tv = card.get("totals_vs_market", [])
        if tv:
            st.markdown("**Totals: P(over) at the market's O/U line** (log loss; 0.693 = coin flip)")
            st.dataframe(pd.DataFrame(tv)[["season", "n", "model_logloss", "market_logloss", "over_rate"]].round(4),
                         hide_index=True)
            st.caption("The totals model is worse than the market's line: treat 'Model total' as context only.")
        st.caption(f"model_card.json generated {card.get('generated_utc', '?')}")

with st.expander("Closing-line value (is the model early or just noisy?)"):
    if not os.path.exists(LOG):
        st.write("No prediction log yet. Every run appends to outputs/prediction_log.csv.")
    else:
        try:
            if os.path.join(PKG, "scripts") not in sys.path:
                sys.path.insert(0, os.path.join(PKG, "scripts"))
            clv = importlib.import_module("clv_report")
            d = clv.build(LOG)
            c = d.dropna(subset=["market_home", "close_home"])
            picks = c[(c["pred_home_win_prob"] - c["market_home"]).abs() >= 0.04]
            if picks.empty:
                st.write(f"{len(d)} logged games; none with a later closing line and a 4+ point gap yet.")
            else:
                side = np.sign(picks["pred_home_win_prob"] - picks["market_home"])
                v = side * (picks["close_home"] - picks["market_home"])
                se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
                st.metric("Mean CLV on the model's side (pts)", f"{100 * v.mean():+.2f}",
                          help="Average move of the closing line toward the model, for games where the model "
                               "and market differed by 4+ points when the prediction ran.")
                st.caption(f"n={len(v)} games, SE {100 * se:.2f} pts. Consistently above 0 by 2+ SE over a few "
                           "hundred games would be real evidence of edge. Full report: scripts/clv_report.py")
        except Exception as exc:
            st.write(f"Could not build the CLV report: {exc}")
