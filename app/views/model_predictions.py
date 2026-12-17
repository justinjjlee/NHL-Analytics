"""Model predictions: the packages/nhl_model slate output, anchored to the betting market.

Reads outputs/predictions_<YYYY-MM-DD>.csv (written by predict_tomorrow.py / run_local.ps1), and
outputs/props_<YYYY-MM-DD>.csv and prop_prices_<YYYY-MM-DD>.csv for the Player props tab (src/props.py, src/espn_odds.py;
backtest in props_card.json). Newer files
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
PROPS_CARD = os.path.join(PKG, "props_card.json")
PROP_STATS = {"sog": "Shots on goal", "points": "Points", "goals": "Goals", "assists": "Assists",
              "blockedShots": "Blocked shots", "saves": "Goalie saves"}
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


def clv_module():
    """scripts/clv_report.py, imported without leaking its `src` package into the app.

    clv_report does `from src.market import ...`, which registers packages/nhl_model/nhl_model/src as the
    top-level `src` and shadows the repo-root src/ that other pages need (Game Recaps' xG code imports
    src.data.apinhle). Hide any existing `src*` modules during the import, then put the app's back."""
    if "clv_report" in sys.modules:
        return sys.modules["clv_report"]
    is_src = lambda k: k == "src" or k.startswith("src.")
    saved = {k: sys.modules.pop(k) for k in [k for k in sys.modules if is_src(k)]}
    path0 = list(sys.path)
    try:
        sys.path.insert(0, os.path.join(PKG, "scripts"))
        return importlib.import_module("clv_report")
    finally:
        for k in [k for k in sys.modules if is_src(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
        sys.path[:] = path0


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


def load_card(path: str = CARD) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def _fair(p):
    """Probability -> American price with no margin."""
    if pd.isna(p) or not 0 < p < 1:
        return ""
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"+{100 * (1 - p) / p:.0f}"


def run_predictions(day: str) -> str:
    out = os.path.join(OUT_DIR, f"predictions_{day}.csv")
    r = subprocess.run([sys.executable, PREDICT, "--date", day, "--out", out], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    return (r.stdout[-1500:] + ("\n" + r.stderr[-1500:] if r.returncode else "")).strip()


def _blend(p_market, p_model, w):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-((1 - w) * lg(p_market) + w * lg(p_model))))



GOALIE_MARK = {"Confirmed": "✓", "Likely": "(likely)", "Expected": "(exp.)", "Unconfirmed": "(unconf.)",
               "manual": "(manual)", "projected": "(proj.)"}
WATCH = os.path.join(OUT_DIR, "goalie_watch.json")


def _goalie(r, side):
    name = r.get(f"goalie_name_{side}")
    src = str(r.get(f"goalie_source_{side}", "") or "")
    if not isinstance(name, str) or not name:
        name = "TBD"
    other = r.get(f"goalie_other_name_{side}")
    clash = f" ⚡ vs {other}" if isinstance(other, str) and other else ""
    return f"{name} {GOALIE_MARK.get(src, '')}".strip() + clash


def watch_status(day: str) -> str:
    """One line about scripts/goalie_watch.py for this slate, or '' if it hasn't run."""
    try:
        with open(WATCH) as f:
            w = json.load(f)
    except Exception:
        return ""
    if w.get("date") != day:
        return ""
    et = lambda t: pd.Timestamp(t).tz_convert("America/New_York").strftime("%I:%M %p").lstrip("0")
    bits = [f"Goalie watch: last check {et(w['last_check'])} ET" if w.get("last_check") else "Goalie watch"]
    if w.get("running") and w.get("next_check"):
        bits.append(f"next {et(w['next_check'])}")
    elif not w.get("running"):
        bits.append("finished" if not w.get("games_pending") else "stopped")
    if w.get("changes"):
        bits.append(f"latest change: {w['changes'][0]['change']}")
    if w.get("last_error"):
        bits.append(f"last error: {w['last_error'][:80]}")
    return " · ".join(bits)


def _pct(x):
    return round(100 * x, 1) if pd.notna(x) else None


def _american(x):
    return f"{int(x):+d}" if pd.notna(x) else ""


def _start_et(x):
    try:
        return pd.Timestamp(x).tz_convert("America/New_York").strftime("%I:%M %p").lstrip("0")
    except Exception:
        return ""


@st.cache_data(ttl=300, show_spinner=False)
def load_scores(day: str) -> pd.DataFrame:
    """Live status and final scores for the slate from the NHL schedule feed (refreshed every 5 min)."""
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        d = _import("data").fetch_schedule(day, nxt)
        return d[["game_pk", "status", "home_score", "away_score", "period_ending"]].rename(
            columns={"status": "res_status", "home_score": "res_home", "away_score": "res_away",
                     "period_ending": "res_period"})
    except Exception:
        return pd.DataFrame(columns=["game_pk", "res_status", "res_home", "res_away", "res_period"])


def _result(r) -> str:
    """'TOR 3–1 ✓' (✓ = the blend's favourite won), 'Live', or ''."""
    st_ = str(r.get("res_status") or "")
    if st_ in ("LIVE", "CRIT"):
        return "Live"
    if st_ not in ("FINAL", "OFF") or pd.isna(r.get("res_home")):
        return ""
    h, a = int(r["res_home"]), int(r["res_away"])
    win = r["home_team"] if h > a else r["away_team"]
    p = r["pred_home_win_prob_blend"] if pd.notna(r["pred_home_win_prob_blend"]) else r["pred_home_win_prob"]
    fav = r["home_team"] if p >= 0.5 else r["away_team"]
    extra = f" {r['res_period']}" if r.get("res_period") in ("OT", "SO") else ""
    return f"{win} {max(h, a)}–{min(h, a)}{extra} " + ("✓" if win == fav else "✗")


def _total_result(r) -> str:
    if str(r.get("res_status") or "") not in ("FINAL", "OFF") or pd.isna(r.get("res_home")) or pd.isna(r["ou_line"]):
        return ""
    t = int(r["res_home"]) + int(r["res_away"])
    side = "over" if t > r["ou_line"] else "under" if t < r["ou_line"] else "push"
    lean = r["p_over_model"] - r["p_over_market"] if pd.notna(r["p_over_model"]) and pd.notna(r["p_over_market"]) else np.nan
    mark = "" if pd.isna(lean) or lean == 0 or side == "push" else (" ✓" if (lean > 0) == (side == "over") else " ✗")
    return f"{t} {side}{mark}"


@st.cache_data(show_spinner=False)
def zamboni_explain(facts: str, n_picks: int):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from dev.zamboni.picks_explainer import explain
    return explain(facts, n_picks)


# ── View state ────────────────────────────────────────────────────────────────────────────────────
# Every view control uses an mp_* session key, so "Reset view" only has to drop those keys.
VIEWS = {
    "Cards": [],  # one card per game (app/exe/game_cards.py) instead of the table
    "Overview": ["Start (ET)", "Matchup", "Home win % (blend)", "Model − market", "DK home / away", "O/U line",
                 "Over: model − market", "Result"],
    "Moneyline": ["Start (ET)", "Matchup", "Home win % (blend)", "Market home %", "Model home %", "Model − market",
                  "DK home / away", "Result"],
    "Totals": ["Start (ET)", "Matchup", "O/U line", "Model total", "Over % market / model", "Over: model − market",
               "Total result"],
    "Goalies": ["Start (ET)", "Matchup", "Away goalie", "Home goalie", "Home win % (blend)", "Model − market"],
}
FILTERS = ["⚠ Check news", "Has line", "Not started"]


# Reset works by versioning the widget keys: bumping the epoch gives every view control a new key, so
# the browser draws it fresh with its default. (Deleting a key resets the value in Python, but the
# browser keeps showing the old selection, so the display and the page disagreed.)
EPOCH = st.session_state.get("mp_epoch", 0)


def K(name: str) -> str:
    return f"mp_{name}_{EPOCH}"


def reset_view():
    for k in [k for k in st.session_state if k.startswith("mp_") and k.endswith(f"_{EPOCH}")]:
        del st.session_state[k]
    st.session_state["mp_epoch"] = EPOCH + 1


# This page is a wide table; the rest of the app stays centered.
st.set_page_config(page_title="Model Predictions · Rinklytics", page_icon="🏒")  # layout: set in app.py

card = load_card(CARD)
w_model = float(card.get("blend_weight_model", 0.1))
w_tot = float(card.get("blend_weight_totals", 0.0))
today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
files = sorted(glob.glob(os.path.join(OUT_DIR, "predictions_*.csv")), reverse=True)
dates = [os.path.basename(f)[12:22] for f in files]

# Page header: title on the left, page actions (Reset view, Settings) on the right; wraps when narrow.
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", wrap=True):
    st.title("Model Predictions", width="content")
    actions = st.container(horizontal=True, width="content", gap="small", vertical_alignment="center")
if not dates:
    st.info("No predictions yet. Open **⚙ Settings** and run today's slate, or run `run_local.ps1`.")

# ── Toolbar: slate · columns · filters ────────────────────────────────────────────────────────────
# A wrapping flex row, not fixed-ratio columns: every control keeps its natural width and moves to the
# next line when the window (or the centered layout, or an open sidebar) runs out of room.
with st.container(horizontal=True, wrap=True, vertical_alignment="bottom", gap="small"):
    day = st.selectbox("Slate", dates, index=0, key=K("day"), width=170,
                       format_func=lambda d: pd.Timestamp(d).strftime("%a %b %d").replace(" 0", " "))
    # required=True: clicking the active view keeps it selected instead of leaving nothing highlighted
    view = st.segmented_control("Columns", list(VIEWS) + ["All"], default="Overview", required=True,
                                key=K("view"))
    filters = st.pills("Show only", FILTERS, selection_mode="multi", default=[], key=K("filters"))
with actions:
    active = len(filters) + (view != "Overview") + (day != (dates[0] if dates else day)) \
        + (not st.session_state.get(K("wide"), True))
    st.button("Reset view" + (f" ({active})" if active else ""), icon=":material/restart_alt:",
              on_click=reset_view, disabled=not active, key=f"mp_reset_{EPOCH}",
              help="Back to the latest slate, Overview columns, no filters and the wide layout")
    settings = st.popover("Settings", icon=":material/settings:")
with settings:
    st.toggle("Wide layout", key=K("wide"), value=True)
    if st.button(f"Run predictions for {today}", icon=":material/play_arrow:", width="stretch",
                 help="Fetches the schedule, ESPN probable goalies and the current DraftKings line, "
                      "retrains, and predicts today's slate (~1 min)"):
        with st.spinner("Predicting..."):
            st.session_state["mp_run_log"] = run_predictions(today)
        st.rerun()
    if st.session_state.get("mp_run_log"):
        st.code(st.session_state["mp_run_log"][-800:], language="text")
if not dates:
    st.stop()

# ── Data ──────────────────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(OUT_DIR, f"predictions_{day}.csv"))
season = int(day[:4]) if int(day[5:7]) >= 8 else int(day[:4]) - 1
market_src = "captured when the prediction ran"
if "market_home" not in df or df["market_home"].isna().all():
    # older prediction files: use the stored pre-game line from the odds feed
    df = df.drop(columns=[c for c in ("market_home", "dk_home", "dk_away", "ou_line", "odds_updated_utc",
                                      "p_over_market", "over_odds", "under_odds") if c in df])
    mk = load_market(season)
    if len(mk):
        df = df.merge(mk[[c for c in ("game_pk", "market_home", "dk_home", "dk_away", "ou_line", "p_over_market",
                                      "over_odds", "under_odds", "odds_updated_utc") if c in mk]],
                      on="game_pk", how="left")
    market_src = "latest stored pre-game line"
for c in ("market_home", "dk_home", "dk_away", "ou_line", "odds_updated_utc", "p_over_market", "over_odds",
          "under_odds"):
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
df["flagged"] = df["gap"].abs() >= FLAG_GAP
df["final"] = df.get("already_final", False)
df["final"] = df["final"].fillna(False).astype(bool)
df = df.merge(load_scores(day), on="game_pk", how="left")
df["final"] = df["final"] | df["res_status"].isin(["FINAL", "OFF"])
# The screen reads these, so picks, callouts and the KPI strip agree with the live scores, not only with
# what was final when the prediction file was written.
df["already_final"] = df["final"]
df["started"] = df["res_status"].isin(["LIVE", "CRIT"]) | (
    pd.to_datetime(df["game_date"], utc=True, errors="coerce") <= pd.Timestamp.now(tz="UTC"))

P = _import("picks")
cand = P.candidates(df, w_model, w_tot)
picks = P.top_picks(cand, 5)
co = P.callouts(cand, 3)
tagged = pd.concat([co[m][k] for m in co for k in ("favorites", "value")]).drop_duplicates(["game_pk", "pick"])
n_callouts = len(tagged)  # a ⭐💰 side sits in both lists; count it once
n_tagged_picks = int(tagged["qualifies"].astype(bool).sum()) if n_callouts else 0

# ── Summary line + KPI strip ──────────────────────────────────────────────────────────────────────
upd = pd.to_datetime(df["odds_updated_utc"].dropna(), utc=True, errors="coerce").dropna()
srcs = pd.concat([df.get("goalie_source_home", pd.Series(dtype=str)),
                  df.get("goalie_source_away", pd.Series(dtype=str))])
n_lines = int(df["market_home"].notna().sum())
if "odds_source" in df and df["odds_source"].notna().any():
    market_src += " via " + " and ".join(sorted(df["odds_source"].dropna().str.split(" \\(").str[0].unique()))
st.caption(
    (f"{n_lines} of {len(df)} games have a DraftKings line, " if n_lines < len(df) else "DraftKings line ")
    + f"{market_src}"
    + (f", updated {upd.max().tz_convert('America/New_York').strftime('%I:%M %p').lstrip('0')} ET" if len(upd) else
       " (no line found)")
    + f" · trained on {int(df['n_train_games'].iloc[0]):,} games · headline = market blended with "
    f"{w_model:.0%} model weight. The model has shown no edge over the market; see **Model quality**.")
KPI_W = 165  # fixed card width: the row wraps instead of squeezing labels into "Goa…"
with st.container(horizontal=True, wrap=True, gap="small"):
    st.metric("Games", len(df), border=True, width=KPI_W,
              help=f"{int(df['final'].sum())} already final" if df["final"].any() else None)
    st.metric("Qualifying picks", len(picks), border=True, width=KPI_W,
              help=f"Sides clearing the top-picks screen (EV {100 * P.MIN_EV:.0f}%+ at the price, using the blend). "
                   f"Favorites & value tags use the raw model's edge instead, so they rarely match: "
                   f"{n_tagged_picks} of the {n_callouts} tagged sides clear the screen. The Bet screen column "
                   "there says why the others don't.")
    st.metric("Check news", int(df["flagged"].sum()), border=True, width=KPI_W,
              help=f"Model {100 * FLAG_GAP:.0f}+ pts from the market: usually missing news, not value")
    st.metric("Goalies confirmed", f"{int((srcs == 'Confirmed').sum())} / {2 * len(df)}", border=True, width=KPI_W,
              help="Daily Faceoff + ESPN. The goalie watch rechecks every 30 min until the last puck drop and "
                   "re-runs the slate when a starter changes. Picks need both goalies confirmed.")

props_path = os.path.join(OUT_DIR, f"props_{day}.csv")
tab_slate, tab_fav, tab_picks, tab_props, tab_inj, tab_quality = st.tabs(
    ["Slate", f"Favorites & value ({n_callouts})", f"Top picks ({len(picks)})", "Player props",
     f"Injuries{' ⚠' if df['flagged'].any() else ''}", "Model quality"])

# ── Slate ─────────────────────────────────────────────────────────────────────────────────────────
EDGE_COLS = ["Model − market", "Over: model − market"]


try:
    from exe import game_cards as GC
except ImportError:  # page run directly from the repo root
    sys.path.insert(0, os.path.join(ROOT, "app"))
    from exe import game_cards as GC


def render_cards(games: pd.DataFrame) -> None:
    """One card per game (app/exe/game_cards.py) with a Details expander underneath."""
    theme = "light"
    try:
        theme = st.context.theme.type or "light"
    except Exception:
        pass
    picks_by = {(int(c["game_pk"]), c["pick"]): c for c in cand.to_dict("records")}
    inj = load_injuries()
    for _, r in games.iterrows():
        res = _result(r)
        res = "" if res == "" else ("LIVE" if res == "Live" else f"FINAL · {res}")
        box = st.container(border=True)  # card and its details read as one unit
        box.html(GC.CSS + GC.EMBED_CSS + GC.card_html(r, picks_by, theme=theme, flag_gap=FLAG_GAP, result=res))
        with box.expander(f"Details · {r['away_team']} @ {r['home_team']}"):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Probabilities (home)**")
                st.markdown(
                    f"- Blend **{_pct(r['pred_home_win_prob_blend'])}%** · market {_pct(r['market_home'])}% · "
                    f"raw model {_pct(r['pred_home_win_prob'])}%\n"
                    f"- Projected goal difference {r.get('pred_goal_diff', float('nan')):+.2f} · total "
                    f"{r['pred_total_goals']:.2f}" + (f" vs line {r['ou_line']:g}" if pd.notna(r["ou_line"]) else ""))
                sides = cand[cand["game_pk"] == r["game_pk"]]
                if len(sides):
                    st.markdown("**Top-picks screen**")
                    st.dataframe(pd.DataFrame({"Side": sides["pick"], "Price": sides["price"].map(lambda v: f"{v:+d}"),
                                               "EV %": (100 * sides["ev"]).round(1), "Status": sides["status"]}),
                                 hide_index=True, width="stretch")
            with d2:
                st.markdown("**Goalies**")
                for side in ("away", "home"):
                    tri = r[f"{side}_team"]
                    up = r.get(f"goalie_updated_{side}")
                    prov = r.get(f"goalie_provider_{side}")
                    st.markdown(f"- {tri}: {_goalie(r, side)}"
                                + (f" · {prov}" if isinstance(prov, str) else "")
                                + (f" · updated {_start_et(up)} ET" if isinstance(up, str) and up else ""))
                if not inj.empty:
                    t = inj[inj["team"].isin([r["away_team"], r["home_team"]])]
                    st.markdown(f"**Injuries (ESPN)** · {len(t)} listed")
                    if len(t):
                        st.dataframe(t[["team", "player", "position", "status", "injury"]], hide_index=True,
                                     width="stretch", height=min(35 * (len(t) + 1) + 3, 250))


def _edge_color(v):
    """Green when the model rates the home team / the over higher than the market, red when lower.
    Shading grows with the gap; gaps under 1 point are left plain (noise)."""
    if v is None or pd.isna(v) or abs(v) < 1:
        return ""
    alpha = 0.12 + 0.43 * min(abs(v), 10) / 10
    rgb = "34, 197, 94" if v > 0 else "239, 68, 68"
    return f"background-color: rgba({rgb}, {alpha:.2f})"


with tab_slate:
    view_df = df
    if "⚠ Check news" in filters:
        view_df = view_df[view_df["flagged"]]
    if "Has line" in filters:
        view_df = view_df[view_df["market_home"].notna()]
    if "Not started" in filters:
        start = pd.to_datetime(view_df["game_date"], utc=True, errors="coerce")
        view_df = view_df[~view_df["final"] & (start > pd.Timestamp.now(tz="UTC"))]
    rows = [{
        "Start (ET)": "Final" if r["final"] else _start_et(r["game_date"]),
        "Matchup": f"{r['away_team']} @ {r['home_team']}" + (" ⚠" if r["flagged"] else ""),
        "Home win % (blend)": _pct(r["pred_home_win_prob_blend"]),
        "Market home %": _pct(r["market_home"]),
        "Model home %": _pct(r["pred_home_win_prob"]),
        "Model − market": _pct(r["gap"]),
        "DK home / away": f"{_american(r['dk_home'])} / {_american(r['dk_away'])}" if pd.notna(r["dk_home"]) else "",
        "O/U line": r["ou_line"] if pd.notna(r["ou_line"]) else None,
        "Model total": round(r["pred_total_goals"], 2),
        "Over % market / model": (f"{_pct(r['p_over_market'])} / {_pct(r['p_over_model'])}"
                                  if pd.notna(r["p_over_market"]) else ""),
        "Over: model − market": (_pct(r["p_over_model"] - r["p_over_market"])
                                 if pd.notna(r["p_over_market"]) and pd.notna(r["p_over_model"]) else None),
        "Away goalie": _goalie(r, "away"),
        "Home goalie": _goalie(r, "home"),
        "Result": _result(r),
        "Total result": _total_result(r),
    } for _, r in view_df.iterrows()]
    if not rows:
        st.info("No games match the filters. Clear them or press **Reset view**.")
    elif view == "Cards":
        render_cards(view_df)
    else:
        table = pd.DataFrame(rows)
        styled = (table.style
                  .map(_edge_color, subset=EDGE_COLS)
                  .format({"Home win % (blend)": "{:.1f}", "Market home %": "{:.1f}", "Model home %": "{:.1f}",
                           "Model − market": "{:+.1f}", "Over: model − market": "{:+.1f}", "O/U line": "{:.1f}",
                           "Model total": "{:.2f}"}, na_rep="–"))
        cc = st.column_config
        st.dataframe(
            styled, hide_index=True, width="stretch",
            height=35 * (len(table) + 1) + 3,  # every game visible, no inner scrollbar
            column_order=None if view == "All" else VIEWS[view],
            column_config={
                "Start (ET)": cc.TextColumn(width="small"),
                "Result": cc.TextColumn(help="Winner and score. ✓ = the pre-game favourite (blend) won, ✗ = upset"),
                "Total result": cc.TextColumn(help="Final total vs the O/U line. ✓/✗ = the model's over/under lean "
                                                   "(vs the market) was right / wrong"),
                "Matchup": cc.TextColumn(pinned=True, width=110, help="⚠ = model 8+ pts from the market"),
                "Home win % (blend)": cc.NumberColumn("Home win %", help="Market price nudged by the model (blend). "
                                                                         "The number to use."),
                "Market home %": cc.NumberColumn("Market %", help="De-vigged DraftKings moneyline"),
                "Model home %": cc.NumberColumn("Model %", help="Raw model, before blending"),
                "Model − market": cc.NumberColumn("Gap (pts)", help="Raw model minus market, home win"),
                "DK home / away": cc.TextColumn("DK home / away"),
                "O/U line": cc.NumberColumn("O/U"),
                "Over % market / model": cc.TextColumn("Over % mkt / model"),
                "Over: model − market": cc.NumberColumn("Over gap (pts)",
                                                        help="Model P(over) minus market P(over) at the posted line"),
                "Away goalie": cc.TextColumn(width="medium"), "Home goalie": cc.TextColumn(width="medium"),
            },
        )
    done = [x for x in rows if x["Result"].endswith(("✓", "✗"))]
    if done:
        fav = sum(x["Result"].endswith("✓") for x in done)
        st.caption(f":material/sports_score: Finished so far: the pre-game favourite won {fav} of {len(done)}. "
                   "Full grading is on **Game Recaps** once the recap is published.")
    if view == "Cards":
        st.caption("Bar and FAIR prices = the blend (market nudged by the model), so FAIR sits close to the posted "
                   "price by design; EV is at that price after the bookmaker's margin. ◆ PICK only when the "
                   "top-picks screen passes. ⚠ CHECK NEWS = raw model 8+ pts from the market. Projected score comes "
                   "from the totals and goal-differential models, which have not beaten the line.")
    else:
        st.caption("Gap colours: 🟩 model higher than the market (home team / over) · 🟥 lower · darker = bigger. "
                   "They show disagreement, not value. ⚠ = 8+ pt gap, check news. "
                   "Goalies (Daily Faceoff, then ESPN): ✓ confirmed · (likely) · (exp.) expected · (unconf.) · "
                   "(proj.) projected from recent usage · ⚡ the two sources name different goalies.")
    ws = watch_status(day)
    if ws:
        st.caption(":material/schedule: " + ws)

# ── Favorites & value ─────────────────────────────────────────────────────────────────────────────


def _callout_table(t):
    st.dataframe(pd.DataFrame({
        "Pick": t["pick"], "Matchup": t["matchup"], "Price": t["price"].map(lambda v: f"{v:+d}"),
        "Win %": (100 * t["p_blend"]).round(1), "Model edge": (100 * t["model_edge"]).round(1),
        "Tag": t["tag"].map(P.TAGS),
        # EV first: a "goalie not confirmed" side below the bar won't become a pick once the goalie is known
        "Bet screen": [f"◆ Top pick · EV {100 * r.ev:+.1f}%" if r.qualifies else
                       r.status if r.status.startswith("EV") else f"EV {100 * r.ev:+.1f}% · {r.status}"
                       for r in t.itertuples()]}),
        hide_index=True, width="stretch",
        column_config={"Win %": st.column_config.NumberColumn(help="Blend (market nudged by the model)"),
                       "Bet screen": st.column_config.TextColumn(
                           width="medium", help="The same side on the Top picks screen: ◆ = it qualifies, "
                                                "otherwise the reason it doesn't"),
                       "Model edge": st.column_config.NumberColumn(
                           format="%+.1f", help="Raw model % minus the price's implied % (margin included)")})


with tab_fav:
    if cand.empty:
        st.info("No DraftKings prices on this slate, so nothing can be tagged. Re-run predictions from ⚙ Settings "
                "to fetch them.")
    else:
        for col, market, title in zip(st.columns(2), ("Moneyline", "Total"), ("Moneylines", "Game totals")):
            d = co[market]
            with col:
                st.subheader(title)
                fav_bar = 100 * P.FAV_MIN_PROB[market]
                st.markdown(f"**⭐ Favorites**: win {fav_bar:.0f}%+ and model edge ≥ {100 * P.FAV_MIN_EDGE:.0f}")
                if len(d["favorites"]):
                    _callout_table(d["favorites"])
                else:
                    st.caption("None on this slate.")
                st.markdown(f"**💰 Value**: model edge {100 * P.VALUE_MIN_EDGE:.0f}+ pts")
                if len(d["value"]):
                    _callout_table(d["value"])
                else:
                    st.caption("None on this slate.")
                if len(d["avoid"]):
                    st.caption("Overpriced favorites (likely winners, but the price is worse than the model): "
                               + ", ".join(f"{r.pick} {r.price:+d} ({100 * r.p_blend:.0f}%, edge "
                                           f"{100 * r.model_edge:+.1f})" for r in d["avoid"].itertuples()))
                if len(d["news"]):
                    st.caption("⚠ Edge too big to trust, check news first: "
                               + ", ".join(f"{r.pick} ({100 * r.model_edge:+.1f})" for r in d["news"].itertuples()))
        corr = P.correlated(co)
        if corr:
            st.warning("Same game called out on both the moneyline and the total: " + ", ".join(corr)
                       + ". Those bets move together; size them as one position.", icon=":material/link:")
        st.caption(
            "Tags describe a side; they are not the bet screen. **Top picks** is the official rule (EV at the "
            "price using the blend, confirmed goalies). Model edge uses the raw model, which has not beaten the "
            "market in backtests (see **Model quality**). Games already final are left out. Thresholds live in "
            "packages/nhl_model/nhl_model/src/picks.py (FAV_MIN_PROB, FAV_MIN_EDGE, VALUE_MIN_EDGE).")

# ── Top picks ─────────────────────────────────────────────────────────────────────────────────────


def _picks_table(t):
    st.dataframe(pd.DataFrame({
        "Matchup": t["matchup"], "Pick": t["pick"], "Price": t["price"].map(lambda v: f"{v:+d}"),
        "Fair %": (100 * t["p_fair"]).round(1), "Blend %": (100 * t["p_blend"]).round(1),
        "EV %": (100 * t["ev"]).round(1), "Why": t["status"]}), hide_index=True, width="stretch",
        column_config={"EV %": st.column_config.NumberColumn(format="%+.1f"),
                       "Why": st.column_config.TextColumn(width="large")})


with tab_picks:
    if cand.empty:
        st.info("No DraftKings prices on this slate, so nothing can be screened. Re-run predictions from ⚙ Settings: "
                "the run takes prices from the NHL feed, or from ESPN when the NHL feed has not posted the slate yet.")
    else:
        if len(picks):
            st.markdown(f"**{len(picks)} side{'s' if len(picks) > 1 else ''} clear the screen**, best EV first.")
            _picks_table(picks)
        else:
            need = P.required_model_gap(w_model)
            st.markdown(
                f"**No bet clears the screen on this slate. That is the normal result.** The model has not shown an "
                f"edge, so it gets only {w_model:.0%} weight. At that weight it would need to beat a −110 line by "
                f"about **{100 * need:.0f} points** to reach {100 * P.MIN_EV:.0f}% EV, far beyond the "
                f"{100 * FLAG_GAP:.0f}-point news filter. Closest sides:")
            _picks_table(P.closest(cand, 5))
            if n_callouts:
                st.caption(f"The {n_callouts} side{'s' if n_callouts > 1 else ''} tagged on **Favorites & value** "
                           "are scored on the raw model's edge, not on EV at the price, so a tag is not a pick. "
                           "Their Bet screen column shows where each one failed this screen.")

        facts = f"Slate: today's games on {day}.\n" + P.summary_facts(cand, picks, w_model, w_tot)
        hist = card.get("pick_rule", [])
        if hist:
            on = [h for h in hist if h.get("news_filter", True)]
            off = [h for h in hist if not h.get("news_filter", True) and h["bets"]]
            facts += ("\nBacktest of this rule: " + "; ".join(
                f"{h['season']} {h['market'].lower()} {h['bets']} bets in {h['games']} games" for h in on) + ".")
            if off:
                facts += (" Without the news filter: " + "; ".join(
                    f"{h['season']} {h['market'].lower()} {h['bets']} bets, ROI {100 * h['roi']:+.0f}% "
                    f"(SE {100 * h['roi_se']:.0f}%)" for h in off) + ".")
        b1, b2 = st.columns([1, 3], vertical_alignment="center")
        ask = b1.button("Explain with Zamboni", icon="🚜", width="stretch",
                        help="The local LLM (Ollama) explains the screen. It never picks bets, and replies citing "
                             "numbers that aren't in the facts are dropped.")
        key = f"mp_llm_{day}_{hash(facts)}"
        if ask:
            with st.spinner("Zamboni is reading the screen..."):
                st.session_state[key] = zamboni_explain(facts, len(picks))
        if key in st.session_state:
            text, status = st.session_state[key]
            b2.caption(status)
            if text:
                st.markdown(f"> {text}")
            else:
                st.markdown("\n".join(f"- {line}" for line in facts.splitlines()))
        else:
            b2.caption("Picks come from fixed rules. The LLM only explains them.")
        with st.expander("Screen rules and track record"):
            st.markdown(
                f"- **Probability:** the blend: market with {w_model:.0%} model weight on moneylines and "
                f"{w_tot:.0%} on totals, both fitted by the backtest. A 0% weight means that model adds nothing "
                "beyond the line.\n"
                f"- **Qualifies when:** EV ≥ {100 * P.MIN_EV:.0f}% at the DraftKings price, the raw model is within "
                f"{100 * FLAG_GAP:.0f} pts of the market, both goalies are Confirmed, and the game isn't final. "
                "Best side per game, top 5.")
            if hist:
                st.dataframe(pd.DataFrame(hist).assign(roi=lambda d: (100 * d["roi"]).round(1),
                                                       roi_se=lambda d: (100 * d["roi_se"]).round(1))
                             .rename(columns={"season": "Season", "market": "Market", "news_filter": "News filter",
                                              "w_model": "Model weight", "games": "Games", "bets": "Bets",
                                              "bets_per_100_games": "Bets / 100 games", "roi": "ROI %",
                                              "roi_se": "ROI SE %"}).round(2),
                             hide_index=True, width="stretch")
                st.caption("Replayed walk-forward: each season uses blend weights fitted on earlier seasons only.")

# ── Injuries ──────────────────────────────────────────────────────────────────────────────────────
# ── Player props ──────────────────────────────────────────────────────────────────────────────────
with tab_props:
    prices_path = os.path.join(OUT_DIR, f"prop_prices_{day}.csv")
    if not os.path.exists(props_path):
        st.info("No player props for this slate. predict_tomorrow.py writes outputs/props_<date>.csv "
                "(re-run the slate from ⚙ Settings).")
    else:
        pr = pd.read_csv(props_path)
        px = pd.read_csv(prices_path) if os.path.exists(prices_path) else pd.DataFrame()
        view = "Projections"
        if len(px):
            view = st.segmented_control("Props view", ["DraftKings lines", "Projections"], default="DraftKings lines",
                                        required=True, key=K("prop_view"), label_visibility="collapsed")
        games = (pr.drop_duplicates("game_pk").assign(
            label=lambda d: np.where(d["teamloc"] == "home", d["opp"] + " @ " + d["team"], d["team"] + " @ " + d["opp"]))
            .set_index("game_pk")["label"])
        avail = [s for s in PROP_STATS if f"{s}_mean" in pr]
        if view == "DraftKings lines":
            avail = [s for s in avail if s in set(px["stat"])]
        with st.container(horizontal=True, wrap=True, vertical_alignment="bottom", gap="small"):
            stat = st.selectbox("Stat", avail, format_func=PROP_STATS.get, key=K("prop_stat"), width=170)
            if view == "Projections":
                lines = sorted(float(c.split("_o")[-1]) for c in pr.columns if c.startswith(f"p_{stat}_o"))
                line = st.selectbox("Line (over)", lines, index=len(lines) // 2, key=K("prop_line_" + stat),
                                    width=120, format_func=lambda v: f"{v:g}")
            else:
                market = st.selectbox("Markets", ["Over/under", "All"], key=K("prop_mkt"), width=140,
                                      help="Over/under = two-sided lines, priced both ways, so the margin can be "
                                           "taken out. All adds one-sided 'N+' and anytime-goal prices, whose "
                                           "implied % still includes DraftKings' margin.")
            game = st.selectbox("Game", ["All games"] + list(games.index), key=K("prop_game"), width=200,
                                format_func=lambda g: g if g == "All games" else games.get(g, str(g)))
            who = st.text_input("Player", key=K("prop_who"), placeholder="search", width=170)

        if view == "DraftKings lines":
            t = px[px["stat"] == stat]
            if market == "Over/under" and t["two_sided"].astype(bool).any():
                t = t[t["two_sided"].astype(bool)]
            elif market == "Over/under":
                st.caption(f"DraftKings has no over/under line for {PROP_STATS[stat].lower()}; showing its "
                           "one-sided prices (margin included in Market %).")
            if game != "All games":
                t = t[t["game_pk"] == game]
            if who:
                t = t[t["name"].fillna("").str.contains(who, case=False, regex=False)]
            ev = t[["ev_over", "ev_under"]].max(axis=1)
            side = np.where(t["ev_under"].fillna(-9) > t["ev_over"], "Under", "Over")
            t = t.assign(best_ev=ev, side=side).sort_values(["best_ev"], ascending=False)
            fmt = lambda v: "" if pd.isna(v) else f"{int(v):+d}"
            moved = np.where(t["over_open"].notna() & (t["over_open"] != t["over_price"]),
                             t["over_open"].map(fmt) + " → " + t["over_price"].map(fmt), "")
            st.dataframe(pd.DataFrame({
                "Player": t["name"], "Team": t["team"], "Pos": t["position"], "Line": t["line"].map(lambda v: f"o{v:g}"),
                "Over": t["over_price"].map(fmt), "Under": t["under_price"].map(fmt),
                "Market %": (100 * t["p_over_market"]).round(1), "Model %": (100 * t["p_over_model"]).round(1),
                "Gap": (100 * t["edge"]).round(1), "Projection": t["model_mean"].round(2),
                "Model side": t["side"], "Model EV %": (100 * t["best_ev"]).round(1), "Over moved": moved}),
                hide_index=True, width="stretch", height=min(35 * (len(t) + 1) + 3, 600),
                column_config={
                    "Market %": st.column_config.NumberColumn(
                        format="%.1f%%", help="DraftKings' P(over). Over/under lines: margin removed (both prices "
                                              "scaled to 100%). One-sided lines: margin included."),
                    "Model %": st.column_config.ProgressColumn("Model %", format="%.1f%%", min_value=0, max_value=100,
                                                               help="Model P(over) at this line"),
                    "Gap": st.column_config.NumberColumn(format="%+.1f", help="Model % minus Market %, points"),
                    "Model EV %": st.column_config.NumberColumn(
                        format="%+.1f", help="Model P x decimal price - 1, for the side the model prefers. "
                                             "Not validated against results yet (see below)."),
                    "Over moved": st.column_config.TextColumn(help="Opening over price → current")})
            upd = pd.to_datetime(px.get("fetched_utc"), utc=True, errors="coerce").dropna()
            two = px[px["two_sided"].astype(bool)]
            bias = 100 * two["edge"].mean() if len(two) else float("nan")
            st.caption(
                f"DraftKings via ESPN{', fetched ' + upd.max().tz_convert('America/New_York').strftime('%I:%M %p').lstrip('0') + ' ET' if len(upd) else ''}"
                f" · {px['playerId'].nunique()} players · no blocked-shots market is offered. "
                f"**These are not picks.** The props model has a backtest against a naive projection, not against "
                f"these prices. On this slate it sits {abs(bias):.1f} points {'below' if bias < 0 else 'above'} the "
                f"market on overs on average, which tilts EV toward one side; that could be the book shading overs "
                f"or the model being off, and only results will tell. Every run is logged to "
                f"outputs/prop_odds_log.csv so the model can be scored against these prices once games are played.")
        else:
            t = pr[pr["position"] == "G"] if stat == "saves" else pr[pr["position"] != "G"]
            if game != "All games":
                t = t[t["game_pk"] == game]
            if who:
                t = t[t["name"].fillna("").str.contains(who, case=False, regex=False)]
            pcol = f"p_{stat}_o{line:g}" if f"p_{stat}_o{line:g}" in t else f"p_{stat}_o{line}"
            t = t.dropna(subset=[f"{stat}_mean"]).sort_values(pcol, ascending=False)
            note = t["goalie_source"] if stat == "saves" else t["injury_status"]
            st.dataframe(pd.DataFrame({
                "Player": t["name"], "Team": t["team"], "Opp": t["opp"], "Pos": t["position"],
                "TOI": t["proj_toi"].round(1), "Projection": t[f"{stat}_mean"].round(2),
                f"P(over {line:g})": (100 * t[pcol]).round(1), "Fair price": t[pcol].map(_fair),
                ("Starter" if stat == "saves" else "Status"): note.fillna("")}),
                hide_index=True, width="stretch", height=min(35 * (len(t) + 1) + 3, 600),
                column_config={f"P(over {line:g})": st.column_config.ProgressColumn(
                    f"P(over {line:g})", format="%.1f%%", min_value=0, max_value=100),
                    "TOI": st.column_config.NumberColumn("Proj. TOI", help="Minutes: average of recent and longer-run ice time"),
                    "Fair price": st.column_config.TextColumn(help="American price with no bookmaker margin")}
                | ({"TOI": None} if stat == "saves" else {}))
            pc = load_card(PROPS_CARD)
            ln = [r for r in pc.get("lines", []) if r["stat"] == stat and abs(r["line"] - line) < 1e-9]
            if ln:
                n = sum(r["n"] for r in ln)
                avg = lambda k: sum(r[k] * r["n"] for r in ln) / n
                lab = lambda y: f"{y}-{(y + 1) % 100:02d}"
                st.caption(
                    f"Walk-forward backtest, {lab(min(r['season'] for r in ln))} to {lab(max(r['season'] for r in ln))} "
                    f"({n:,} {'starts' if stat == 'saves' else 'player-games'}): over {line:g} hit "
                    f"{100 * avg('actual_rate'):.1f}% vs {100 * avg('model_p'):.1f}% projected; log loss "
                    f"{avg('model_logloss'):.4f} vs {avg('naive_logloss'):.4f} for a naive recent-average projection.")
            st.caption("Fair price = the model's probability with no margin; compare it with the DraftKings lines "
                       "view. Not picks. Lineups are each team's last game minus ESPN Out/IR, so late scratches "
                       "are missed. "
                       + ("Saves assume the listed starter plays the full game; a pulled goalie lands under."
                          if stat == "saves" else ""))

with tab_inj:
    flagged = df[df["flagged"]]
    slate_teams = sorted(set(df["home_team"]) | set(df["away_team"]))
    flag_teams = sorted(set(flagged["home_team"]) | set(flagged["away_team"]))
    inj = load_injuries()
    if inj.empty:
        st.write("Injury list unavailable (ESPN).")
    else:
        teams = st.multiselect("Teams", slate_teams, default=flag_teams or None, key=K(f"inj_teams_{day}"),  # per slate: another slate's teams may not be options
                               placeholder="All teams on the slate",
                               help="Defaults to the teams in ⚠ games")
        show = inj[inj["team"].isin(teams or slate_teams)][
            ["team", "player", "position", "status", "injury", "return_date", "comment"]].copy()
        show["comment"] = show["comment"].fillna("").str.slice(0, 140)
        if show.empty:
            st.write("No listed injuries for these teams.")
        else:
            st.dataframe(show.sort_values(["team", "status"]), hide_index=True, width="stretch",
                         column_config={"team": "Team", "player": "Player", "position": "Pos",
                                        "status": "Status", "injury": "Injury", "return_date": "Return",
                                        "comment": st.column_config.TextColumn("Note", width="large")})
    st.caption("Source: ESPN. The model doesn't use injuries. Long absences show up partly in recent team "
               "form, new ones don't.")

# ── Model quality ─────────────────────────────────────────────────────────────────────────────────
with tab_quality:
    stk = card.get("stacking", {})
    dis = {d["bucket"]: d for d in card.get("disagreement", [])}
    big = [dis[k] for k in ("model >=8 pts below", "model >=8 pts above") if k in dis]
    st.markdown(
        "**Use the blend or the market price, not the raw model.** "
        + (f"A stacking test finds {'an edge' if stk.get('edge') else 'no information beyond the market'} "
           f"(held-out log loss {stk['logloss_stacked']:.3f} with the model, {stk['logloss_market']:.3f} with the "
           "market alone). " if stk else "")
        + ("When the model and market differ by 8+ points: "
           + "; ".join(f"model {100 * b['model']:.0f}%, market {100 * b['market']:.0f}%, actual "
                       f"{100 * b['actual']:.0f}% (n={b['n']})" for b in big) + ". " if big else "")
        + "Run late in the day, when more starters are confirmed and the line is closer to closing.")
    if not card:
        st.write("Run `python scripts/backtest.py` from packages/nhl_model/nhl_model to generate model_card.json.")
    else:
        q1, q2 = st.columns(2)
        mg = card.get("market_games", {})
        cov = {str(c["season"]): c for c in card.get("coverage", [])}
        with q1:
            if mg:
                st.markdown("**Moneyline log loss on games with a pre-game line** (lower is better)")
                st.dataframe(pd.DataFrame([{
                    "Season": f"{s}-{str(int(s) + 1)[2:]}", "Games": v["n"],
                    "Coverage": f"{v['n'] / cov[s]['games']:.0%}" if s in cov and cov[s]["games"] else "",
                    "Model": round(v["model_logloss"], 4), "Market": round(v["market_logloss"], 4)}
                    for s, v in mg.items()]), hide_index=True, width="stretch")
                st.caption("Low-coverage seasons aren't reliable comparisons.")
            tv = card.get("totals_vs_market", [])
            if tv:
                st.markdown("**Totals: P(over) at the posted line** (log loss; 0.693 = coin flip)")
                st.dataframe(pd.DataFrame(tv)[["season", "n", "model_logloss", "market_logloss", "over_rate"]]
                             .round(4).rename(columns={"season": "Season", "n": "Games", "model_logloss": "Model",
                                                       "market_logloss": "Market", "over_rate": "Over rate"}),
                             hide_index=True, width="stretch")
        with q2:
            if dis:
                st.markdown("**When the model disagrees with the market**")
                st.dataframe(pd.DataFrame(card["disagreement"]).round(3)
                             .rename(columns={"bucket": "Gap", "n": "Games", "model": "Model", "market": "Market",
                                              "actual": "Actual", "closer": "Closer"}),
                             hide_index=True, width="stretch")
            st.markdown("**Closing-line value**")
            if not os.path.exists(LOG):
                st.write("No prediction log yet. Every run appends to outputs/prediction_log.csv.")
            else:
                try:
                    d = clv_module().build(LOG)
                    c = d.dropna(subset=["market_home", "close_home"])
                    gaps = c[(c["pred_home_win_prob"] - c["market_home"]).abs() >= 0.04]
                    if gaps.empty:
                        st.caption(f"{len(d)} logged games; none yet with a later closing line and a 4+ pt gap.")
                    else:
                        side = np.sign(gaps["pred_home_win_prob"] - gaps["market_home"])
                        v = side * (gaps["close_home"] - gaps["market_home"])
                        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
                        st.metric("Mean CLV on the model's side (pts)", f"{100 * v.mean():+.2f}", border=True,
                                  help="Average move of the closing line toward the model, in games where the "
                                       "model and market differed by 4+ pts when the prediction ran.")
                        st.caption(f"n={len(v)}, SE {100 * se:.2f} pts. Real evidence of an edge would be 2+ SE "
                                   "above 0 over a few hundred games.")
                except Exception as exc:
                    st.write(f"Could not build the CLV report: {exc}")
        st.caption(f"model_card.json generated {card.get('generated_utc', '?')}")
