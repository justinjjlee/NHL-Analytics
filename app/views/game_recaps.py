"""Game Recaps & AI Narratives View for Rinklytics Dashboard.

Features:
- Historical Date Selector: Calendar date picker + pre-compiled Lakehouse archive browser.
- Instant Cached Retrieval: Seamlessly loads historical slates from `jjerlee/nhl-analytics`.
- Verified Game Scripts: Audits period-by-period flow (no false 'thrillers').
- Goaltender & Defensive Sacrifice: Evaluates save composure, blocked shots, and turnover margins.
- Games-Played Sensitivity: Distinguishes early-season noise (<25 GP) from mid-season identities and late-season playoff races.
- Pythagorean Expectations: Identifies teams over/underperforming their underlying goal differentials.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
import pandas as pd
import streamlit as st

try:
    from dev.agent.scoreboard.agent import ScoreboardAgent
    from dev.agent.scoreboard.dataset_store import HFScoreboardStore
    from dev.agent.scoreboard.env_utils import is_local_streamlit, discover_model_name
    from dev.agent.scoreboard.narrator import expand_first_mention_abbreviations, format_milestone_badge
    from dev.agent.scoreboard.skills import ShiftAndTrendDataProvider
    from dev.zamboni.recap_engine import reconcile_slate_and_games_records
except ImportError:
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from dev.agent.scoreboard.agent import ScoreboardAgent
    from dev.agent.scoreboard.dataset_store import HFScoreboardStore
    from dev.agent.scoreboard.env_utils import is_local_streamlit, discover_model_name, discover_hf_token
    from dev.agent.scoreboard.narrator import expand_first_mention_abbreviations, format_milestone_badge
    from dev.agent.scoreboard.skills import ShiftAndTrendDataProvider
    from dev.zamboni.recap_engine import reconcile_slate_and_games_records

try:
    from exe.data_loader import load_scoreboard_box_and_odds
except ImportError:
    try:
        from app.exe.data_loader import load_scoreboard_box_and_odds
    except ImportError:
        load_scoreboard_box_and_odds = None

try:
    from exe import model_bridge
except ImportError:
    try:
        from app.exe import model_bridge
    except ImportError:
        model_bridge = None


def format_engine_badge(model_name: str) -> str:
    """Format human-readable badge for the active narrative engine writing out the exact model."""
    if not model_name:
        return "Algorithmic Guardrails (v1)"
    m = str(model_name).strip()
    m_low = m.lower()

    if "hf-space" in m_low or "zerogpu" in m_low or "rinklytics" in m_low:
        sub = m.replace("hf-space/", "").replace("zerogpu/", "").strip()
        if sub and sub.lower() not in ("rinklytics", "space", "hf-space", "default"):
            return f"Hugging Face Space - Rinklytics ({sub})"
        active_model = discover_model_name("nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8")
        return f"Hugging Face Space - Rinklytics ({active_model})"
    elif "lm-studio" in m_low:
        clean_name = m.replace("lm-studio/", "").strip()
        return f"LM Studio ({clean_name})"
    elif "remote-endpoint" in m_low:
        clean_name = m.replace("remote-endpoint/", "").strip()
        return f"Remote Endpoint ({clean_name})"
    elif "llama" in m_low:
        return f"Hugging Face Router ({m})"
    elif "algorithmic" in m_low:
        return "Algorithmic Guardrails (v1)"
    else:
        return f"{m}"


@st.cache_resource
def get_store() -> HFScoreboardStore:
    """Singleton cached store connecting to Hugging Face dataset."""
    return HFScoreboardStore()


def _infer_season_label_from_date(d_str: str) -> str:
    """Fallback helper to map YYYY-MM-DD to NHL season string like '2025 - 2026'."""
    try:
        dt = datetime.strptime(d_str[:10], "%Y-%m-%d")
        start_yr = dt.year if dt.month >= 9 else dt.year - 1
        return f"{start_yr} - {start_yr + 1}"
    except Exception:
        return "Unknown Season"


@st.cache_data(ttl=600)
def get_available_game_dates_with_counts() -> tuple[list[str], dict[str, int], dict[str, list[str]], dict[str, str]]:
    """
    Returns:
      - sorted_dates_desc: All valid game dates (YYYY-MM-DD) sorted descending
      - game_counts_by_date: Mapping of YYYY-MM-DD -> completed game count
      - seasons_to_dates: Ordered mapping of Season ('YYYY - YYYY') -> descending list of YYYY-MM-DD
      - date_to_season: Mapping of YYYY-MM-DD -> Season ('YYYY - YYYY')
    """
    game_counts: dict[str, int] = {}
    date_to_season: dict[str, str] = {}

    if load_scoreboard_box_and_odds is not None:
        try:
            box_df, _, available_dates = load_scoreboard_box_and_odds()
            if box_df is not None and not box_df.empty and "date" in box_df.columns:
                date_strs = pd.to_datetime(box_df["date"]).dt.strftime("%Y-%m-%d")
                gid_col = "gameid" if "gameid" in box_df.columns else ("gameId" if "gameId" in box_df.columns else None)
                if gid_col:
                    tmp = box_df.assign(_d=date_strs)
                    counts = tmp.groupby("_d")[gid_col].nunique()
                    first_gid = tmp.groupby("_d")[gid_col].first()
                    for d_str, cnt in counts.items():
                        if int(cnt) > 0:
                            d_key = str(d_str)
                            game_counts[d_key] = int(cnt)
                            gid_str = str(first_gid.get(d_str, ""))
                            if len(gid_str) >= 4 and gid_str[:4].isdigit():
                                sy = int(gid_str[:4])
                                date_to_season[d_key] = f"{sy} - {sy + 1}"
                            else:
                                date_to_season[d_key] = _infer_season_label_from_date(d_key)
                else:
                    counts = (box_df.assign(_d=date_strs).groupby("_d").size() // 2).clip(lower=1)
                    for d_str, cnt in counts.items():
                        if int(cnt) > 0:
                            d_key = str(d_str)
                            game_counts[d_key] = int(cnt)
                            date_to_season[d_key] = _infer_season_label_from_date(d_key)
            elif available_dates is not None and len(available_dates) > 0:
                for d_obj in available_dates:
                    d_str = d_obj.strftime("%Y-%m-%d") if hasattr(d_obj, "strftime") else str(d_obj)[:10]
                    game_counts[d_str] = game_counts.get(d_str, 1)
                    date_to_season[d_str] = _infer_season_label_from_date(d_str)
        except Exception:
            pass

    if not game_counts:
        try:
            box_dir = PROJECT_ROOT / "latest" / "box"
            if box_dir.exists():
                for csv_file in sorted(box_dir.glob("*_box.csv"), reverse=True):
                    df_b = pd.read_csv(csv_file, usecols=lambda c: c in ("gameDate", "date", "gameId", "gameid"))
                    d_col = "gameDate" if "gameDate" in df_b.columns else ("date" if "date" in df_b.columns else None)
                    gid_col = "gameid" if "gameid" in df_b.columns else ("gameId" if "gameId" in df_b.columns else None)
                    if d_col and not df_b.empty:
                        d_strs = pd.to_datetime(df_b[d_col]).dt.strftime("%Y-%m-%d")
                        if gid_col:
                            tmp = df_b.assign(_d=d_strs)
                            counts = tmp.groupby("_d")[gid_col].nunique()
                            first_gid = tmp.groupby("_d")[gid_col].first()
                            for d_str, cnt in counts.items():
                                if int(cnt) > 0:
                                    d_key = str(d_str)
                                    game_counts[d_key] = int(cnt)
                                    gid_str = str(first_gid.get(d_str, ""))
                                    if len(gid_str) >= 4 and gid_str[:4].isdigit():
                                        sy = int(gid_str[:4])
                                        date_to_season[d_key] = f"{sy} - {sy + 1}"
                                    else:
                                        date_to_season[d_key] = _infer_season_label_from_date(d_key)
                        else:
                            counts = (df_b.assign(_d=d_strs).groupby("_d").size() // 2).clip(lower=1)
                            for d_str, cnt in counts.items():
                                if int(cnt) > 0:
                                    d_key = str(d_str)
                                    game_counts[d_key] = int(cnt)
                                    date_to_season[d_key] = _infer_season_label_from_date(d_key)
        except Exception:
            pass

    if not game_counts:
        try:
            store = get_store()
            for d_str in store.get_available_historical_dates():
                d_key = str(d_str)
                game_counts[d_key] = 1
                date_to_season[d_key] = _infer_season_label_from_date(d_key)
        except Exception:
            pass

    if not game_counts:
        try:
            agent = ScoreboardAgent()
            latest = agent.get_latest_date()
            game_counts[latest] = 1
            date_to_season[latest] = _infer_season_label_from_date(latest)
        except Exception:
            fallback = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
            game_counts[fallback] = 1
            date_to_season[fallback] = _infer_season_label_from_date(fallback)

    sorted_dates = sorted(game_counts.keys(), reverse=True)
    seasons_map: dict[str, list[str]] = {}
    for d_str in sorted_dates:
        s_label = date_to_season.get(d_str) or _infer_season_label_from_date(d_str)
        date_to_season[d_str] = s_label
        seasons_map.setdefault(s_label, []).append(d_str)

    sorted_seasons = sorted(seasons_map.keys(), reverse=True)
    seasons_to_dates = {s: seasons_map[s] for s in sorted_seasons}
    return sorted_dates, game_counts, seasons_to_dates, date_to_season


@st.cache_data(ttl=600)
def get_latest_table_game_date() -> str:
    """Finds the most recent completed game date available in the primary box scores table."""
    sorted_dates, _, _, _ = get_available_game_dates_with_counts()
    return sorted_dates[0]


def run_generation_pipeline(target_date: str, store: HFScoreboardStore, is_local: bool) -> bool:
    """Executes full slate analysis, LLM journalistic synthesis, and stores recaps."""
    with st.spinner(f"Analyzing NHL slate and synthesizing narratives for {target_date}..."):
        agent = ScoreboardAgent()
        if is_local:
            is_healthy, lm_model, alarm_err = agent.narrator.check_lm_studio_health()
            if not is_healthy and agent.narrator.model_mode in ("lm-studio", "auto"):
                st.warning(
                    f"⚠️ **LM Studio Offline**: Cannot reach local server at `{agent.narrator.lm_studio_url}` ({alarm_err}). "
                    "Recaps will be generated using the deterministic Algorithmic Guardrail Engine."
                )
        else:
            import os
            is_space_up, space_name, space_note = agent.narrator.check_hf_space_health()
            if agent.narrator._can_use_zerogpu():
                active_space_model = discover_model_name(getattr(agent.narrator, "zerogpu_model_id", "nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8"))
                st.info(f"⚡ **Hugging Face Space Runtime ({space_name})**: Connected to ZeroGPU. Synthesizing verified recaps via in-process `{active_space_model}`.")
            else:
                custom_endpoint = (
                    agent.narrator.hf_llm_endpoint
                    or os.environ.get("HF_LLM_URL")
                    or os.environ.get("OPENAI_BASE_URL")
                    or os.environ.get("LLM_BASE_URL")
                )
                if custom_endpoint:
                    st.info(f"🌐 **Remote LLM Endpoint Connected**: Synthesizing recaps via `{custom_endpoint}`.")
                else:
                    st.info(
                        f"ℹ️ **Production Runtime ({space_name})**: Connected. "
                        "Reading pre-generated LLM recaps from dataset; on-demand runs use the deterministic Algorithmic Guardrail Engine (set `HF_LLM_URL` in Space Secrets for remote LLM inference)."
                    )

        try:
            analyzed_slate = agent.analyze_slate(target_date)
            analyzed_games = analyzed_slate.games
        except Exception as e:
            st.error(f"Error fetching data for {target_date}: {e}")
            return False

        if not analyzed_games:
            st.warning(
                f"ℹ️ No completed NHL games were found for **{target_date}**. "
                "This date may have been an off-day, holiday break, or off-season."
            )
            return False

        # Record to Hugging Face dataset store
        store._load_tables(refresh_remote=True)
        slate_model = getattr(analyzed_slate, "generator_model", "algorithmic-guardrails-v1")
        game_model = (
            getattr(analyzed_games[0], "generator_model", "algorithmic-guardrails-v1")
            if analyzed_games
            else "algorithmic-guardrails-v1"
        )
        store.record_slate(analyzed_slate, generator_model=slate_model)
        store.record_games(analyzed_games, generator_model=game_model)

        # Push to Hugging Face if HF_TOKEN is present
        if store.token:
            sync_res = store.sync_to_huggingface(
                commit_message=f"Update Scoreboard recaps for {target_date} ({slate_model})"
            )
            if sync_res.get("success"):
                st.toast("☁️ Synced to Hugging Face dataset `insights/scoreboard/` (jjerlee/nhl-analytics)!")
                if not is_local:
                    store.clear_local_cache()

        # Free temporary GPU and CPU memory
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if not is_local and getattr(agent.narrator, "last_zerogpu_error", None):
            st.warning(f"⚠️ Note on ZeroGPU execution: {agent.narrator.last_zerogpu_error}")

        st.success(f"Successfully generated recaps for {target_date}!")
        return True





def render_editorial_guide_expander():
    """Renders the educational guide, partial skillsets, and statistical aggregation rules."""
    with st.expander("📖 AI Editorial Guide, Skillsets & Statistical Aggregation Rules", expanded=False):
        tab_rules, tab_skillsets, tab_guardrails = st.tabs([
            "📐 Statistical Aggregation Rules",
            "🎯 Takeaway & Skillset Taxonomy",
            "🛡️ Active Factual Guardrails",
        ])

        with tab_rules:
            st.markdown(
                "NHL analytical reporting and AI recaps rely on strict mathematical boundaries. "
                "Learn what statistical telemetry can be validly aggregated versus what must never be conflated."
            )
            col_can, col_cannot = st.columns(2)

            with col_can:
                st.markdown("#### ✅ What CAN Be Aggregated")
                st.markdown(
                    r"""- **Individual Scoring Points ($P = G + A$)**:
  Total individual points is the sum of goals and assists. A player with 1G, 2A records **3 points**.
- **Team Final Score ($\sum G_p + \text{OT/SO}$)**:
  The official score is the sum of chronological period goals plus any decisive OT/SO goal.
- **Goaltending Workload ($\text{SOG Against} = \text{Saves} + \text{Goals Allowed}$)**:
  $\text{Save \%} = \frac{\text{Saves}}{\text{SOG Against}}$. Saves reconcile with pucks directed on net.
- **Shot Attempt Hierarchy (Corsi & Fenwick)**:
  - $\text{Fenwick (FF)} = \text{SOG} + \text{Missed Shots}$ (unblocked attempts)
  - $\text{Corsi (CF)} = \text{SOG} + \text{Missed Shots} + \text{Blocked Shots}$ (total shot attempts)
  - $\text{CF\%} = \frac{\text{CF}}{\text{CF} + \text{CA}} \times 100\%$ (territorial puck possession)
- **Turnover Margin ($\text{Margin} = \text{Takeaways} - \text{Giveaways}$)**:
  Reflects puck possession leverage and forechecking efficiency.
- **Standings Points (2-1-0 Point System)**:
  Regulation Win = 2 pts, OT/SO Win = 2 pts, OTL = 1 pt, Regulation Loss = 0 pts."""
                )

            with col_cannot:
                st.markdown("#### ❌ What CANNOT Be Conflated")
                st.markdown(
                    r"""- **Goals $\neq$ Points (Zero-Goal Playmakers)**:
  A player with **0 goals and 3 assists has 3 points, but ZERO goals**. They must *never* be described as scoring goals or 'factoring into 3 goals' (which misleads readers into thinking they scored). They are a pure playmaker.
- **Assists $\neq$ Goals**:
  Assists reflect primary or secondary puck distribution. They aggregate into points, but are never goals.
- **Goaltender Saves $\neq$ Skater Blocked Shots**:
  **Goaltenders make saves; skaters make blocks.** Skaters sacrifice their bodies to block shot attempts before they reach the crease. Skaters never make saves; goalies never block shots.
- **Shootout Rounds $\neq$ Skater Game Goals**:
  Shootout tiebreaker goals do not count toward individual skater goals or official boxscore goals. Only 1 team goal is credited to the winner.
- **Shots on Goal (SOG) $\neq$ Total Shot Attempts (Corsi)**:
  A team can lead in SOG but trail in Corsi if the opponent blocks many attempts. SOG tests the goaltender; Corsi measures territorial zone control.
- **Standings Points $\neq$ Game Score**:
  The 2 points awarded in the league standings for a win must never be confused with goals scored in the game."""
                )

        with tab_skillsets:
            st.markdown(
                "#### How the Editorial Engine Classifies Highlights & Tactical Takeaways\n"
                "To maintain absolute factual integrity, the analyzer assigns specialized takeaway badges based on player telemetry:"
            )
            taxonomy_data = [
                {
                    "Badge / Category": "🎯 Playmaker Alert",
                    "Criteria": "3+ Points with 0 Goals (e.g. 0G, 3A)",
                    "Narration Focus": "Celebrates primary/secondary distribution, vision, and transition passing without confusing assists with goals.",
                    "Example": "C. Fowler (3 assists, 3 total points) orchestrated the offense.",
                },
                {
                    "Badge / Category": "🔥 Offensive Catalyst",
                    "Criteria": "3+ Points with Both Goals and Assists (e.g. 1G, 2A)",
                    "Narration Focus": "Highlights multi-dimensional scoring threat, breaking down both finishing and distribution.",
                    "Example": "K. Kaprizov registered 3 points (1 goal, 2 assists).",
                },
                {
                    "Badge / Category": "🚨 Multi-Goal / Hat Trick Alert",
                    "Criteria": "2+ or 3+ Individual Goals Scored",
                    "Narration Focus": "Spotlights high-volume finishing, shooting efficiency, and offensive anchor role.",
                    "Example": "M. Boldy scored 3 goals on 8 shots on net.",
                },
                {
                    "Badge / Category": "🛡️ Defensive Wall",
                    "Criteria": "3+ Blocked Shots by a Skater",
                    "Narration Focus": "Recognizes defensive sacrifice and body-in-the-lane shot suppression.",
                    "Example": "J. Brodin sacrificed his body for 4 blocked shots.",
                },
                {
                    "Badge / Category": "💥 Heavy Forecheck",
                    "Criteria": "4+ Body Checks (Hits) Delivered",
                    "Narration Focus": "Details aggressive forechecking pressure and physical disruption in the neutral and offensive zones.",
                    "Example": "Y. Trenin delivered 7 body checks, sustaining pressure.",
                },
                {
                    "Badge / Category": "🧱 Brick Wall Performance",
                    "Criteria": "30+ Saves or ≥ .930 SV% in a Victory",
                    "Narration Focus": "Goaltender high-danger composure, rebound control, and game-stealing capability.",
                    "Example": "F. Gustavsson turned aside 38 of 40 shots (.950 SV%).",
                },
            ]
            st.dataframe(pd.DataFrame(taxonomy_data), use_container_width=True, hide_index=True)
            st.info(
                "💡 **Skillset Reading Tip:** When evaluating a game recap, cross-reference the player takeaways "
                "with the **Line Shift Chemistry & Past 5 Games (L5) Trends** table in the game expander below. "
                "This reveals whether an offensive outburst was fueled by sustained 5-on-5 territorial control (CF% > 55%) "
                "or opportunistic counter-strikes against the run of play."
            )

        with tab_guardrails:
            st.markdown(
                "#### Deterministic Verification & Factual Guardrails\n"
                "Before any AI recap is published or stored, it undergoes multi-tiered algorithmic validation:"
            )
            g1, g2 = st.columns(2)
            with g1:
                st.markdown(
                    "1. **Non-Scorer Factual Guardrail (`non_scorer_skaters`)**:\n"
                    "   Cross-checks every skater who recorded 0 goals in the official NHL boxscore. If the LLM claims a non-scorer "
                    "   'scored', 'potted a goal', or 'found the net', the narrative is instantly rejected and regenerated.\n\n"
                    "2. **Goaltender & Skater Role Separation**:\n"
                    "   Verifies that skaters are never credited with making saves, and goaltenders are never credited with scoring goals "
                    "   (except rare accredited goalie goals).\n\n"
                    "3. **Score & Winner Reconciliation**:\n"
                    "   Validates that the winning team, losing team, and final score exactly match the tabulated game summary."
                )
            with g2:
                st.markdown(
                    "4. **Period Summation Validation**:\n"
                    "   Ensures period-by-period goal distributions match the official final score and that shootout tallies aren't conflated.\n\n"
                    "5. **Reasoning Token Purification (`clean_llm_narrative`)**:\n"
                    "   Purges internal thought processes (`<think>...</think>`), drafting notes, or preamble text emitted by deep-reasoning models.\n\n"
                    "6. **Deterministic Algorithmic Fallback Engine**:\n"
                    "   If local LLM servers (LM Studio) or ZeroGPU containers are unreachable, the system automatically falls back "
                    "   to `algorithmic-guardrails-v1` to maintain continuous availability and 100% mathematical precision."
                )


def render_model_scorecard(target_date: str, game_records: list) -> dict:
    """Pre-game model vs result for the slate. Returns {game_id: one-line summary} for the game cards.
    Hidden entirely when no pre-game predictions exist for these games."""
    if model_bridge is None or not game_records:
        return {}
    res = pd.DataFrame([{"game_pk": g.get("game_id"), "home_score": g.get("home_score"),
                         "away_score": g.get("away_score"), "period_ending": g.get("period_ending")}
                        for g in game_records])
    try:
        graded, summary = model_bridge.grade_results(res)
        sc = model_bridge.model_module("scorecard")
    except Exception:
        return {}
    if not summary.get("games"):
        return {}
    lines = {int(r["game_pk"]): sc.game_line(r) for _, r in graded.iterrows()}
    live = summary["sources"] == ["live"]
    src = ("live pre-game predictions (last run before puck drop)" if live else
           "walk-forward backtest predictions (trained on earlier seasons, actual starters)"
           if summary["sources"] == ["backtest"] else "live pre-game runs where logged, backtest otherwise")
    with st.container(border=True):
        st.markdown("### Pre-game model vs result")
        st.caption(f"Source: {src}. Favourite = market price nudged by the model (blend). "
                   "One night is a small sample; see Model Predictions → Model quality for the long run.")
        with st.container(horizontal=True, wrap=True, gap="small"):
            st.metric("Favourites won", f"{summary['favourites_won']} / {summary['games']}", border=True, width=175)
            if summary["with_market"]:
                st.metric("Log loss: blend vs market", f"{summary['ll_blend']:.3f} / {summary['ll_market']:.3f}",
                          border=True, width=230, help="Lower is better. Only games with a pre-game line.")
            if summary["model_side_games"]:
                st.metric("Model's side vs market", f"{summary['model_side_won']} / {summary['model_side_games']}",
                          border=True, width=190, help="Games where the model disagreed with the market: how often "
                                                       "the team it leaned toward won")
            if summary["total_lean_games"]:
                st.metric("O/U lean right", f"{summary['total_lean_right']} / {summary['total_lean_games']}",
                          border=True, width=175)
            u = summary["biggest_upset"]
            st.metric("Biggest upset", f"{u['winner']} {100 * u['p_winner']:.0f}%", border=True, width=175,
                      help=f"{u['matchup']}: pre-game win chance of the team that won")
        table = pd.DataFrame({
            "Matchup": graded["away_team"] + " @ " + graded["home_team"],
            "Final": graded["away_score"].astype(int).astype(str) + "–" + graded["home_score"].astype(int).astype(str),
            "Winner": graded["winner"],
            "Winner's pre-game %": (100 * graded["p_winner_blend"]).round(1),
            "Market home %": (100 * graded["market_home"]).round(1),
            "Model home %": (100 * graded["p_model"]).round(1),
            "Favourite won": graded["favourite_won"].map({True: "✓", False: "✗"}),
            "O/U": graded["ou_line"], "Total": graded["total"].astype(int),
            "Model O/U lean": graded["model_total_lean"].fillna("").astype(str) + graded["model_total_lean_right"].map(
                {1.0: " ✓", 0.0: " ✗"}).fillna(""),
            "Source": graded["source"],
        }).sort_values("Winner's pre-game %")
        with st.expander("Game-by-game", expanded=False):
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Winner's pre-game %": st.column_config.ProgressColumn(
                             format="%.0f%%", min_value=0, max_value=100)})
        st.markdown(sc.slate_prose(summary, target_date))  # written by code: always correct
        key = f"recap_model_take_{target_date}"
        b1, b2 = st.columns([1, 3], vertical_alignment="center")
        if b1.button("Zamboni's take", icon="🚜", key=f"btn_{key}", width="stretch",
                     help="The local LLM retells the summary above in Zamboni's voice. Replies that change a "
                          "number, add a name or judge the model are dropped."):
            with st.spinner("Zamboni is reviewing the slate..."):
                st.session_state[key] = model_bridge.zamboni_results_take(
                    sc.slate_prose(summary, target_date, log_loss=False))
        if key in st.session_state:
            text, status = st.session_state[key]
            b2.caption(status)
            if text:  # a dropped reply shows nothing extra: the summary above already covers it
                st.markdown(f"> {text}")
        else:
            b2.caption("The summary is written by code from the model and the stored lines; Zamboni only retells it.")
    return lines


def render_game_recaps_view():
    st.markdown(
        '<h1 style="display:flex; align-items:center; gap:12px; margin-bottom:0.2rem; flex-wrap:wrap;">'
        'Game Recaps (by Zamboni) '
        '<span style="background-color:#CE0E2D; color:white; font-size:0.42em; font-weight:700; '
        'padding:3px 10px; border-radius:999px; letter-spacing:0.06em; text-transform:uppercase; '
        'vertical-align:middle;">AGENT ZAMBONI Verified</span>'
        '</h1>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Daily NHL game recaps, 5v5 line-shift chemistry, Expected Goals (xG) & GSAx telemetry, "
        "powered and audited by the unified **AGENT ZAMBONI** architecture."
    )
    st.info(
        "ℹ️ **AGENT ZAMBONI Editorial & Verification Architecture:** Game recaps and league-wide slate reviews are "
        "synthesized and audited through AGENT ZAMBONI's **State Projection** and **Strategic Deterministic Reflection** "
        "pipeline, ensuring 100% mathematical reconciliation between headlines, prose, and measured box-score, "
        "play-by-play, and shift telemetry."
    )
    render_editorial_guide_expander()

    store = get_store()
    (
        available_game_dates,
        game_counts_by_date,
        seasons_to_dates,
        date_to_season,
    ) = get_available_game_dates_with_counts()
    latest_table_date = available_game_dates[0]
    recorded_dates_set = set(store.get_available_historical_dates())

    # 1. Initialize and strictly snap selected date to an available game date
    if (
        "recap_target_date" not in st.session_state
        or st.session_state.recap_target_date not in available_game_dates
    ):
        st.session_state.recap_target_date = latest_table_date

    target_date = st.session_state.recap_target_date
    season_options = list(seasons_to_dates.keys())
    current_season = date_to_season.get(target_date, season_options[0])
    if current_season not in season_options:
        current_season = season_options[0]
    current_season_idx = season_options.index(current_season)

    def _format_game_date_option(d_str: str) -> str:
        try:
            return datetime.strptime(d_str, "%Y-%m-%d").strftime("%a, %b %d, %Y")
        except Exception:
            return d_str

    is_local = is_local_streamlit()
    if not store.is_slate_recorded(target_date) or not store.is_slate_llm_generated(target_date):
        store._load_tables(refresh_remote=not is_local)

    is_recorded = store.is_slate_recorded(target_date)
    is_llm = store.is_slate_llm_generated(target_date) if is_recorded else False
    slate_record = store.get_slate_record(target_date) if is_recorded else None
    game_records = store.get_games_for_date(target_date) if is_recorded else []
    has_narratives = bool(
        is_recorded and slate_record and game_records and any(g.get("narrative_recap") for g in game_records)
    )

    # Check if background ZeroGPU auto-synthesis worker is currently active
    lock_file = store.local_dir / ".synthesis.lock"
    if not is_local and lock_file.exists():
        try:
            import time as _time
            lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
            if _time.time() - float(lock_data.get("started_at", 0)) < 600:
                st.info(
                    f"⚡ **ZeroGPU Auto-Synthesis Active**: Background worker is currently synthesizing LLM recaps for "
                    f"**{lock_data.get('date', target_date)}**. Refresh in ~60 seconds to view upgraded LLM insights."
                )
        except Exception:
            pass


    trigger_generate = False

    # Check for direct URL trigger parameter (?trigger=true or ?run=true)
    try:
        if "trigger" in st.query_params or "run" in st.query_params:
            trigger_generate = True
            for k in ("trigger", "run"):
                if k in st.query_params:
                    del st.query_params[k]
    except Exception:
        pass

    # -------------------------------------------------------------------------
    # 2. Season Selector + Date Selector
    # -------------------------------------------------------------------------
    col_season, col_date = st.columns([1, 2], vertical_alignment="bottom")
    with col_season:
        selected_season = st.selectbox(
            "Select Season",
            options=season_options,
            index=current_season_idx,
            help="Filter available game dates by NHL season.",
            key="recap_season_selectbox",
        )
        if selected_season != current_season:
            st.session_state.recap_target_date = seasons_to_dates[selected_season][0]
            st.rerun()

    season_dates = seasons_to_dates.get(selected_season, available_game_dates)
    season_date_idx = season_dates.index(target_date) if target_date in season_dates else 0

    with col_date:
        selected_date_str = st.selectbox(
            "Select Game Date",
            options=season_dates,
            index=season_date_idx,
            format_func=_format_game_date_option,
            help="Only dates with completed NHL games in the selected season are shown.",
            key="recap_valid_game_date_selectbox",
        )
        if selected_date_str != st.session_state.recap_target_date:
            st.session_state.recap_target_date = selected_date_str
            st.rerun()

    # Trigger generation pipeline if requested via query parameter
    if trigger_generate:
        success = run_generation_pipeline(target_date, store, is_local)
        if success:
            store._load_tables()
            st.rerun()

    # -------------------------------------------------------------------------
    # 3. Check Narrative Generation Status (Warning Sign if Not Generated)
    # -------------------------------------------------------------------------
    if not has_narratives:
        st.warning(f"⚠️ Game recaps and analytical narratives are not currently available for **{_format_game_date_option(target_date)}**.")
        st.info("💡 Recaps for newly concluded slates are automatically generated and synchronized to the Hugging Face dataset.")
        return

    st.success(f"Loaded recaps for **{target_date}**.")

    # Reconcile slate_record and game_records via Agent Zamboni Recap Engine
    slate_record, game_records = reconcile_slate_and_games_records(target_date, slate_record, game_records)

    # -------------------------------------------------------------------------
    # 3. Slate Summary KPI Cards
    # -------------------------------------------------------------------------
    slate_gen = slate_record.get("generator_model", "algorithmic-guardrails-v1")
    slate_engine_badge = format_engine_badge(slate_gen)
    st.subheader(slate_record.get('slate_headline', f'NHL Slate Overview — {target_date}'))
    st.caption(
        f"**Editorial Engine:** {slate_engine_badge} • **Pipeline:** AGENT ZAMBONI State Projection & Reflection Critic  \n"
        f"**Data Quality:** 100% Reconciled & Audited Against Measured Telemetry"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Games", slate_record.get("total_games", 0))
    m2.metric(
        "Total Goals (Avg/Gm)",
        f"{slate_record.get('total_goals', 0)} ({float(slate_record.get('avg_goals_per_game', 0.0)):.1f})",
    )
    m3.metric(
        "Home vs Road Wins",
        f"{slate_record.get('home_wins', 0)} - {slate_record.get('away_wins', 0)}",
    )
    m4.metric("Overtime / Shootouts", slate_record.get("overtime_games", 0))

    # --- THREE STARS OF THE NIGHT PODIUM ---
    three_stars_json = slate_record.get("three_stars_json")
    if three_stars_json:
        try:
            stars = json.loads(three_stars_json)
            if stars:
                st.markdown("### Three Stars of the Night")
                star_cols = st.columns(len(stars))
                for i, star in enumerate(stars):
                    with star_cols[i]:
                        medal = "🥇" if star.get("star_num") == 1 else ("🥈" if star.get("star_num") == 2 else "🥉")
                        st.markdown(f"**{medal} #{star.get('star_num')} Star: {star.get('name')}**")
                        st.caption(f"{star.get('team')} • {star.get('position')} | {star.get('stat_summary')}")
        except Exception:
            pass

    # --- SLATE FULL NARRATIVE EXPANDER ---
    slate_narrative = slate_record.get("slate_narrative")
    if slate_narrative:
        with st.expander("League Slate Media Review", expanded=False):
            st.markdown(expand_first_mention_abbreviations(slate_narrative))

    model_lines = render_model_scorecard(target_date, game_records)

    st.divider()

    # -------------------------------------------------------------------------
    # 4. Individual Game Recaps with Verified Guardrails
    # -------------------------------------------------------------------------
    st.subheader(f"Game Recaps ({len(game_records)} Games on {target_date})")

    script_badges = {
        "WIRE_TO_WIRE": "Wire-to-Wire Command",
        "CONTROLLED_LATE_PUSH": "Controlled Late Push",
        "COMEBACK_WIN": "3rd-Period Comeback",
        "TRUE_THRILLER": "See-Saw Thriller",
        "WALK_OFF_OT_SO": "Sudden-Death Walk-Off",
        "BLOWOUT": "Offensive Rout",
        "REGULATION": "Regulation",
    }

    dec_map = {"REG": "Final", "OT": "Final/OT", "SO": "Final/SO"}

    def _clean_rating(val: Any) -> str:
        if not val:
            return ""
        return str(val).replace("_", " ").title()

    for game in game_records:
        script_key = game.get("game_script_type", "REGULATION")
        badge = script_badges.get(script_key, "Regulation")
        period_ending = game.get("period_ending", "REG")
        dec_label = dec_map.get(period_ending, period_ending)

        header_label = (
            f"{badge} • {game.get('away_team')} {game.get('away_score')} @ "
            f"{game.get('home_team')} {game.get('home_score')} "
            f"({dec_label}) — {game.get('headline')}"
        )

        with st.expander(header_label):
            st.markdown(f"### {game.get('headline')}")
            game_gen = game.get("generator_model", "algorithmic-guardrails-v1")
            game_engine_badge = format_engine_badge(game_gen)

            # Resolve xG metrics
            away_xg = game.get("away_xg")
            home_xg = game.get("home_xg")
            away_xg_pct = game.get("away_xg_pct")
            home_xg_pct = game.get("home_xg_pct")
            try:
                a_stats = json.loads(game.get("away_stats_json", "{}"))
                h_stats = json.loads(game.get("home_stats_json", "{}"))
                if away_xg is None or pd.isna(away_xg) or float(away_xg) == 0.0:
                    away_xg = float(a_stats.get("xg", 0.0))
                    home_xg = float(h_stats.get("xg", 0.0))
                    away_xg_pct = float(a_stats.get("xg_pct", 50.0))
                    home_xg_pct = float(h_stats.get("xg_pct", 50.0))
            except Exception:
                pass

            xg_caption = ""
            if away_xg and float(away_xg) > 0:
                xg_caption = f"  \n**Expected Goals (xG):** {game.get('away_team')} {float(away_xg):.2f} ({float(away_xg_pct):.1f}%) @ {game.get('home_team')} {float(home_xg):.2f} ({float(home_xg_pct):.1f}%)"

            st.caption(
                f"**Game Script:** {badge}  \n"
                f"**Engine:** {game_engine_badge}  \n"
                f"**Data Quality:** Reconciled & Audited"
                f"{xg_caption}"
            )

            # Game Narrative Story (with first-mention abbreviations expanded)
            st.markdown(expand_first_mention_abbreviations(game.get("narrative_recap", "")))
            try:
                model_line = model_lines.get(int(game.get("game_id")))
            except (TypeError, ValueError):
                model_line = None
            if model_line:
                st.caption(f"📈 {model_line}")

            # Standout Milestones
            milestones_str = game.get("milestones_json")
            if milestones_str:
                try:
                    milestones = json.loads(milestones_str)
                    if milestones:
                        st.markdown("#### Detected Milestones")
                        for m in milestones:
                            st.markdown(f"- {format_milestone_badge(m.get('category', ''), m.get('title', ''), m.get('description', ''))}")
                except Exception:
                    pass

            # Optional Statistical Breakdown & Box Score Tables
            show_tables = st.checkbox(
                "Show Detailed Box Score & Analytical Tables",
                value=False,
                key=f"show_tables_{game.get('game_id')}",
            )
            if show_tables:
                # A. Goaltending Breakdown Table (with GSAx)
                goalie_json = game.get("goalie_performance_json")
                if goalie_json:
                    try:
                        g_data = json.loads(goalie_json)
                        if g_data:
                            st.markdown("#### Goaltending Performance & Goals Saved Above Expected (GSAx)")
                            g_rows = []
                            for role in ("winner", "loser"):
                                if role in g_data:
                                    p = g_data[role]
                                    row_dict = {
                                        "Goaltender": p.get("name"),
                                        "Team": p.get("team"),
                                        "Dec": p.get("decision"),
                                        "Saves / Shots": f"{p.get('saves')}/{p.get('shots_against')}",
                                        "SV%": f"{p.get('save_pct', 0.0)*100:.1f}%",
                                    }
                                    if "gsax" in p and p.get("gsax") is not None:
                                        row_dict["xGA"] = f"{float(p.get('xga', 0.0)):.2f}"
                                        row_dict["GSAx"] = f"{float(p.get('gsax', 0.0)):+.2f}"
                                        dsave_raw = float(p.get("dsave_pct", 0.0))
                                        xsave_raw = float(p.get("xsave_pct", 0.0))
                                        dsave_pct_pts = dsave_raw * 100.0 if (abs(dsave_raw) <= 1.0 and xsave_raw <= 1.0) else dsave_raw
                                        row_dict["dSV%"] = f"{dsave_pct_pts:+.1f}%"
                                    row_dict["Workload Rating"] = _clean_rating(p.get("rating"))
                                    row_dict["Assessment"] = p.get("assessment")
                                    g_rows.append(row_dict)
                            if g_rows:
                                st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)
                    except Exception:
                        pass

                # A2. Expected Goals & Danger Zone Quality
                xg_json = game.get("xg_summary_json")
                if xg_json:
                    try:
                        x_data = json.loads(xg_json) if isinstance(xg_json, str) else xg_json
                        if x_data and "danger_zones" in x_data:
                            st.markdown("#### Expected Goals (xG) & Shot Quality Distribution")
                            dz = x_data.get("danger_zones", {})
                            a_team = str(game.get('away_team'))
                            h_team = str(game.get('home_team'))
                            a_dz = dz.get(a_team, {})
                            h_dz = dz.get(h_team, {})
                            
                            dz_rows = [
                                {
                                    "Shot Metric / Danger Zone": "High Danger Chances (Slot & Crease <= 20 ft)",
                                    f"{a_team}": str(a_dz.get("HIGH", 0)),
                                    f"{h_team}": str(h_dz.get("HIGH", 0)),
                                },
                                {
                                    "Shot Metric / Danger Zone": "Medium Danger Chances (20-35 ft)",
                                    f"{a_team}": str(a_dz.get("MEDIUM", 0)),
                                    f"{h_team}": str(h_dz.get("MEDIUM", 0)),
                                },
                                {
                                    "Shot Metric / Danger Zone": "Low Danger Chances (Perimeter > 35 ft)",
                                    f"{a_team}": str(a_dz.get("LOW", 0)),
                                    f"{h_team}": str(h_dz.get("LOW", 0)),
                                },
                                {
                                    "Shot Metric / Danger Zone": "Total Expected Goals (xG)",
                                    f"{a_team}": f"{float(x_data.get('away_xg', away_xg or 0.0)):.2f} ({float(x_data.get('away_xg_pct', away_xg_pct or 50.0)):.1f}%)",
                                    f"{h_team}": f"{float(x_data.get('home_xg', home_xg or 0.0)):.2f} ({float(x_data.get('home_xg_pct', home_xg_pct or 50.0)):.1f}%)",
                                },
                            ]
                            st.dataframe(pd.DataFrame(dz_rows), use_container_width=True, hide_index=True)
                    except Exception:
                        pass

                # B. Defensive Sacrifice & Physicality Table
                def_json = game.get("defensive_effort_json")
                if def_json:
                    try:
                        d_data = json.loads(def_json)
                        if "away" in d_data and "home" in d_data:
                            st.markdown("#### Defensive Effort & Physicality")
                            a = d_data["away"]
                            h = d_data["home"]
                            def_rows = [
                                {
                                    "Metric": "Blocked Shots",
                                    f"{game.get('away_team')}": f"{a.get('blocked_shots')} ({_clean_rating(a.get('blocks_rating'))})",
                                    f"{game.get('home_team')}": f"{h.get('blocked_shots')} ({_clean_rating(h.get('blocks_rating'))})",
                                },
                                {
                                    "Metric": "Body Checks (Hits)",
                                    f"{game.get('away_team')}": f"{a.get('hits')} ({_clean_rating(a.get('hits_rating'))})",
                                    f"{game.get('home_team')}": f"{h.get('hits')} ({_clean_rating(h.get('hits_rating'))})",
                                },
                                {
                                    "Metric": "Giveaways (Turnovers)",
                                    f"{game.get('away_team')}": str(a.get("giveaways")),
                                    f"{game.get('home_team')}": str(h.get("giveaways")),
                                },
                                {
                                    "Metric": "Takeaways",
                                    f"{game.get('away_team')}": str(a.get("takeaways")),
                                    f"{game.get('home_team')}": str(h.get("takeaways")),
                                },
                                {
                                    "Metric": "Shots Allowed",
                                    f"{game.get('away_team')}": f"{a.get('shots_allowed')} ({_clean_rating(a.get('shot_suppression'))})",
                                    f"{game.get('home_team')}": f"{h.get('shots_allowed')} ({_clean_rating(h.get('shot_suppression'))})",
                                },
                            ]
                            st.dataframe(pd.DataFrame(def_rows), use_container_width=True, hide_index=True)
                    except Exception:
                        pass

                # C. Season Standings & Pythagorean Analytics Table
                season_json = game.get("season_standings_json")
                if season_json:
                    try:
                        s_data = json.loads(season_json)
                        if s_data:
                            st.markdown("#### Season Progression & Pythagorean Expectation")
                            s_rows = []
                            for side in ("away", "home"):
                                if side in s_data:
                                    ctx = s_data[side]
                                    s_rows.append({
                                        "Team": ctx.get("team"),
                                        "GP": ctx.get("gp"),
                                        "Record": ctx.get("record"),
                                        "PTS": ctx.get("pts"),
                                        "PTS%": f"{ctx.get('pts_pct', 0.0)*100:.1f}%",
                                        "GF": ctx.get("gf"),
                                        "GA": ctx.get("ga"),
                                        "Diff": f"{ctx.get('goal_diff', 0):+d}",
                                        "Pyth Exp %": f"{ctx.get('pyth_pct', 0.0)*100:.1f}%",
                                        "Luck/Variance": f"{ctx.get('pyth_diff', 0.0)*100:+.1f}%",
                                        "Season Stage": _clean_rating(ctx.get("stage")),
                                    })
                            if s_rows:
                                st.dataframe(pd.DataFrame(s_rows), use_container_width=True, hide_index=True)
                                stage_desc = s_data.get("away", {}).get("stage_narrative", "")
                                if stage_desc:
                                    st.caption(f"**Sample-Size Context:** {stage_desc}")
                    except Exception:
                        pass

                # D. Line Shift Chemistry & Past 5 Games (L5) Trend Table
                try:
                    gid_int = int(game.get("game_id", 0))
                    away_tri = str(game.get("away_team", ""))
                    home_tri = str(game.get("home_team", ""))
                    away_sp = ShiftAndTrendDataProvider.get_team_shift_trend_profile(gid_int, away_tri, home_tri, is_home=False)
                    home_sp = ShiftAndTrendDataProvider.get_team_shift_trend_profile(gid_int, home_tri, away_tri, is_home=True)

                    shift_rows = []
                    for sp in (away_sp, home_sp):
                        if sp and sp.has_shift_data:
                            for u in sp.forward_lines[:4] + sp.defense_pairs[:3]:
                                shift_rows.append({
                                    "Team": sp.team_abbrev,
                                    "Unit": u.unit_label,
                                    "Skaters": u.unit_players,
                                    "TOI": f"{u.toi_formatted} ({u.toi_share_pct:.1f}%)",
                                    "P3 Shift": f"{u.p3_deployment_shift_pct:+.1f}%",
                                    "CF-CA (CF%)": f"{u.cf}-{u.ca} ({u.cf_pct:.1f}%)",
                                    "SOG": f"{u.sf}-{u.sa}",
                                    "GF-GA": f"{u.gf}-{u.ga}",
                                    "Line Status (vs L5)": _clean_rating(u.line_change_status),
                                    "Δ CF% vs L5": f"{u.delta_cf_pct_vs_l5:+.1f}% (L5: {u.l5_baseline_cf_pct:.1f}%)",
                                    "L5 Trend Verdict": _clean_rating(u.l5_trend_verdict),
                                    "Impact": f"{u.line_impact_score:.1f} ({_clean_rating(u.performance_tier)})",
                                })
                    if shift_rows:
                        st.markdown("#### Line Shift Chemistry & Past 5 Games (L5) Trends")
                        st.dataframe(pd.DataFrame(shift_rows), use_container_width=True, hide_index=True)
                        st.caption(
                            "**Table Legend:** **TOI** = Time on Ice (% share of team unit time) • "
                            "**P3 Shift** = Period 3 deployment share change vs. Periods 1–2 • "
                            "**CF-CA (CF%)** = Corsi For vs. Corsi Against (total shot-attempt share) • "
                            "**SOG** = Shots on Goal For–Against • **GF-GA** = On-Ice Goals For–Against • "
                            "**L5** = Rolling Last 5 Games baseline."
                        )
                        for sp in (away_sp, home_sp):
                            if sp and sp.has_shift_data and sp.best_line:
                                st.caption(
                                    f"**{sp.team_abbrev} Standout Unit:** "
                                    f"{expand_first_mention_abbreviations(sp.best_line.line_story_summary)}"
                                )
                except Exception:
                    pass

    st.divider()

    # -------------------------------------------------------------------------
    # 5. Advanced Analytics & Methodology Reference Guide
    # -------------------------------------------------------------------------
    with st.expander("📚 Expected Goals (xG) & Goaltender Analytics (GSAx) Educational Guide", expanded=False):
        st.markdown(
            """
            ### Understanding Expected Goals (xG) & Goals Saved Above Expected (GSAx)

            Traditional hockey statistics like **Shots on Goal (SOG)** and **Save Percentage (SV%)** treat all shots equally—a 60-foot wrist shot from the blue line counts the exact same as a cross-crease one-timer from the low slot. 

            **Rinklytics Expected Goals (xG)** and **Goals Saved Above Expected (GSAx)** isolate true scoring danger and goaltender performance from defensive structure.

            ---

            #### 1. What is Expected Goals (xG)?
            **Expected Goals (xG)** measures the mathematical probability that an unblocked shot attempt will result in a goal. Every shot is assigned an xG value between $0.00$ ($0\%$) and $1.00$ ($100\%$) based on empirical NHL historical tracking:
            - **Shooting Distance ($d$):** Euclidean distance from the shot coordinate $(x, y)$ to the center of the attacking net $(89, 0)$. Closer shots dramatically increase goal probability.
            - **Shooting Angle ($\\theta$):** Angular deviation from the net's centerline. Sharp-angle shots near the goal line have significantly lower conversion rates than head-on slot shots.
            - **Shot Type:** Deflections ($+0.60$ log-odds boost) and tip-ins ($+0.50$) are significantly more dangerous than standard wrist shots or perimeter slapshots.
            - **Rebounds & Transition:** Rapid unblocked shots within 3.0 seconds of a prior save receive a rebound multiplier ($+0.70$ log-odds boost) as the goalie is in recovery motion.
            - **Game State & Strength:** Man-advantage opportunities create wider passing lanes and screen efficiency.

            #### 2. Danger Zone Taxonomy
            - **High Danger (HD):** Shots within **20 feet** of the net and within a **$45^\circ$ cone** (the low and high slot, crease). Historical NHL conversion: **$\sim 18-25\%$**.
            - **Medium Danger (MD):** Shots between **20 and 35 feet**, or sharp-angle shots inside 20 feet. Historical conversion: **$\sim 8-12\%$**.
            - **Low Danger (LD):** Perimeter point shots, blue-line bids ($>35$ feet), and wide-angle attempts. Historical conversion: **$\sim 2-4\%$**.

            #### 3. What is Goals Saved Above Expected (GSAx)?
            Raw Save Percentage ($SV\%$) is biased by defensive quality—a goalie behind an elite defensive team faces mostly low-danger point shots, inflating their save percentage.
            
            **Goals Saved Above Expected (GSAx)** isolates the goaltender's true contribution:
            $$\\text{GSAx} = \\text{Expected Goals Against (xGA)} - \\text{Actual Goals Against (GA)}$$

            - **Positive GSAx ($> +1.0$):** The goaltender "stole" goals, making saves on high-probability chances. A performance of $+1.50$ or higher triggers a **Goalie Theft Alert**.
            - **Negative GSAx ($< -1.0$):** The goaltender surrendered soft goals that an average NHL goaltender would be expected to stop.
            - **Delta Save % ($dSV\%$):** Difference between actual save percentage and expected save percentage ($dSV\% = SV\% - xSV\%$).

            #### 4. Individual Skater Generation (ixG)
            **ixG (Individual Expected Goals)** quantifies the quality of scoring chances generated directly by a skater's own stick. Players with high ixG consistently penetrate the inner slot to create high-probability looks regardless of finishing luck.
            """
        )


if __name__ == "__main__" or "page" in locals():
    render_game_recaps_view()
