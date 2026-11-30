import streamlit as st
import pandas as pd
import os
import glob
from datetime import datetime, timedelta
import plotly.graph_objects as go

def get_data_path(rel_path):
    """Helper function to get correct data paths regardless of run location"""
    # Start with the current file location
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up to the project root (from /app/exe to /)
    project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
    # Construct the absolute path to the data
    return os.path.join(project_root, rel_path)

def format_odds_value(odds_val):
    if odds_val is None or pd.isna(odds_val):
        return ""
    
    is_positive = odds_val > 0
    abs_val = abs(odds_val)
    
    if abs_val >= 1000:
        formatted = f"{int(round(abs_val / 1000.0))}k"
    else:
        formatted = f"{int(round(abs_val))}"
        
    return f"+{formatted}" if is_positive else f"-{formatted}"

def american_to_implied_prob(odds_val):
    """Convert American odds (e.g., -150 or +130) into raw implied probability."""
    if odds_val is None or pd.isna(odds_val):
        return None
    try:
        v = float(odds_val)
    except (TypeError, ValueError):
        return None
    if v == 0:
        return None
    if v < 0:
        return (-v) / (-v + 100.0)
    return 100.0 / (v + 100.0)


def devig_two_way(home_odds, away_odds):
    """Return de-vigged (home_prob, away_prob) tuple summing to 1.0, or (None, None)."""
    ph = american_to_implied_prob(home_odds)
    pa = american_to_implied_prob(away_odds)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None, None
    total = ph + pa
    return ph / total, pa / total


try:
    from exe.data_loader import (
        load_scoreboard_box_and_odds as load_hf_scoreboard,
        load_full_odds_markets as load_hf_full_odds,
    )
except ImportError:
    try:
        from data_loader import (
            load_scoreboard_box_and_odds as load_hf_scoreboard,
            load_full_odds_markets as load_hf_full_odds,
        )
    except ImportError:
        load_hf_scoreboard = None
        load_hf_full_odds = None

@st.cache_data(max_entries=1, ttl=3600)
def load_box_scores_and_odds():
    """
    Load all box score data and betting odds data.
    Primary: Hugging Face datasets (data/games.parquet and data/odds.parquet).
    Backup: Local latest/box directory and GitHub repository.
    Returns dataframes with the scores, odds, and a list of available dates.
    """
    if load_hf_scoreboard is not None:
        try:
            box_df, odds_df, available_dates = load_hf_scoreboard()
            if box_df is not None and len(available_dates) > 0:
                return box_df, odds_df, available_dates
        except Exception:
            pass

    # Backup: Load directly from local latest/box/ files
    try:
        # Use absolute paths for box score files
        box_dir = get_data_path('latest/box')
        box_files = glob.glob(f"{box_dir}/*box.csv")
        
        if not box_files:
            st.error(f"No box score files found. Please check data directory: {box_dir}")
            return None, None, []
        
        # Sort files for consistent processing
        box_files.sort(reverse=True)
        
        # Create empty list to store dataframes
        box_dfs = []
        
        # Load data from all files
        for file in box_files:
            try:
                temp_df = pd.read_csv(file)
                # Add to list of dataframes
                box_dfs.append(temp_df)
            except Exception as e:
                st.warning(f"Error loading file {file}: {e}")
                continue
        
        if not box_dfs:
            st.error("No valid data found in any box score files.")
            return None, None, []
        
        # Concatenate all box score dataframes
        box_df = pd.concat(box_dfs, ignore_index=True)
        
        # Find all odds files
        odds_files = glob.glob(f"{box_dir}/*odds.csv")
        # 2025, added US and Canada, use US odds for 
        odds_files_us = glob.glob(f"{box_dir}/*odds_US.csv")
        # Combine the two
        odds_files = odds_files + odds_files_us
        odds_df = None
        
        if odds_files:
            # Sort files for consistent processing
            odds_files.sort(reverse=True)
            
            # Create empty list to store dataframes
            odds_dfs = []
            
            # Load data from all files
            for file in odds_files:
                try:
                    temp_df = pd.read_csv(file)
                    # If gameId column exist, change the name to gameid
                    if 'gameId' in temp_df.columns:
                        temp_df = temp_df.rename(columns={'gameId': 'gameid'})
                    # Filter for MONEY_LINE_2_WAY odds only
                    temp_df = temp_df[temp_df['odds_description'] == 'MONEY_LINE_2_WAY']
                    # Add to list of dataframes
                    odds_dfs.append(temp_df)
                except Exception as e:
                    st.warning(f"Error loading odds file {file}: {e}")
                    continue
            
            if odds_dfs:
                # Concatenate all odds dataframes
                odds_df = pd.concat(odds_dfs, ignore_index=True)
                # Drop duplicates to ensure we have one odds entry per game
                odds_df = odds_df.drop_duplicates(subset=['gameid'])
        
        # Convert date column to datetime
        box_df['date'] = pd.to_datetime(box_df['date'])
        
        # Remove duplicates if any
        box_df = box_df.drop_duplicates()
        
        # Sort by date descending
        box_df = box_df.sort_values('date', ascending=False)
        
        # Get list of available dates
        available_dates = box_df['date'].dt.date.unique()
        
        return box_df, odds_df, available_dates
    
    except Exception as e:
        st.error(f"Error processing data: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None, None, []

def get_team_logo_url(tricode):
    """
    Generate URL for team logo based on tricode
    """
    return f"https://assets.nhle.com/logos/nhl/svg/{tricode}_light.svg"

def create_scoreboard_card(
    iter_home_team,
    iter_away_team,
    home_score,
    away_score,
    game_date,
    game_status,
    home_odds=None,
    away_odds=None,
    market_mode="MONEY_LINE_2_WAY",
    line=None,
    home_qualifier="",
    away_qualifier="",
    draw_odds=None,
    is_pregame=None,
    is_fr=False,
):
    """
    Create a styled card for a game scoreboard with multi-market odds context
    (Moneyline + implied win %, Puck Line spread, Over/Under total, or 3-Way Regulation + Draw)
    and a pre-game vs. in-game snapshot fidelity badge.
    """
    home_logo = get_team_logo_url(iter_home_team)
    away_logo = get_team_logo_url(iter_away_team)
    game_date_str = game_date.strftime("%a, %b %d")

    def _to_float(val):
        if val is None or pd.isna(val):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    home_odds_f = _to_float(home_odds)
    away_odds_f = _to_float(away_odds)
    line_f = _to_float(line)
    draw_odds_f = _to_float(draw_odds)

    has_both_odds = home_odds_f is not None and away_odds_f is not None
    has_both_scores = (
        home_score is not None and not pd.isna(home_score)
        and away_score is not None and not pd.isna(away_score)
    )

    home_prob, away_prob = (
        devig_two_way(home_odds_f, away_odds_f)
        if (market_mode == "MONEY_LINE_2_WAY" and has_both_odds)
        else (None, None)
    )

    def _render_odds_cell(val, qual, prob, is_fav):
        if val is None or pd.isna(val):
            return
        odds_str = format_odds_value(val)
        qual_s = str(qual or "").strip()
        color_css = "color:#28a745;font-weight:600;" if is_fav else ""
        if market_mode == "PUCK_LINE" and qual_s:
            top_txt = f"{qual_s}"
            sub_txt = odds_str
        elif market_mode == "OVER_UNDER" and qual_s:
            top_txt = f"{qual_s}"
            sub_txt = odds_str
        elif prob is not None:
            top_txt = odds_str
            sub_txt = f"{prob * 100:.0f}%"
        else:
            top_txt = odds_str
            sub_txt = ""
        sub_html = f"<div style='font-size:10px;color:#6c757d;line-height:1.1;'>{sub_txt}</div>" if sub_txt else ""
        st.markdown(
            f"<div style='text-align:center;line-height:1.2;'>"
            f"<span style='{color_css}font-size:12px;white-space:nowrap;'>{top_txt}</span>"
            f"{sub_html}</div>",
            unsafe_allow_html=True,
        )

    with st.container():
        st.markdown("<hr style='margin: 5px 0; border-width: 0.5px'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-size:11px; margin:2px 0; text-align:center;'>{game_date_str} • {game_status}</p>",
            unsafe_allow_html=True,
        )

        # Away team row
        col1, col2, col_odds, col_score = st.columns([0.8, 1, 0.9, 0.6])
        with col1:
            st.markdown(
                f"""<div style="display: flex; justify-content: center; align-items: center; height: 40px; margin: 0;">
                    <img src="{away_logo}" width="35" style="vertical-align: middle; margin: auto 0;">
                </div>""",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(f"<p style='text-align:center; font-weight:bold; margin:5px 0;'>{iter_away_team}</p>", unsafe_allow_html=True)
        with col_odds:
            away_fav = has_both_odds and market_mode in ("MONEY_LINE_2_WAY", "MONEY_LINE_3_WAY") and (home_odds_f > away_odds_f)
            _render_odds_cell(away_odds_f, away_qualifier, away_prob, away_fav)
        with col_score:
            score_disp = away_score if (away_score is not None and not pd.isna(away_score)) else ""
            if has_both_scores and away_score > home_score:
                st.markdown(f"<p style='color:#28a745;text-align:center;font-weight:bold;font-size:16px;margin:5px 0;'>{score_disp}</p>", unsafe_allow_html=True)
            else:
                st.markdown(f"<p style='text-align:center;font-weight:bold;font-size:16px;margin:5px 0;'>{score_disp}</p>", unsafe_allow_html=True)

        # Home team row
        col1, col2, col_odds, col_score = st.columns([0.8, 1, 0.9, 0.6])
        with col1:
            st.markdown(
                f"""<div style="display: flex; justify-content: center; align-items: center; height: 40px; margin: 0;">
                    <img src="{home_logo}" width="35" style="vertical-align: middle; margin: auto 0;">
                </div>""",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(f"<p style='text-align:center; font-weight:bold; margin:5px 0;'>{iter_home_team}</p>", unsafe_allow_html=True)
        with col_odds:
            home_fav = has_both_odds and market_mode in ("MONEY_LINE_2_WAY", "MONEY_LINE_3_WAY") and (home_odds_f < away_odds_f)
            _render_odds_cell(home_odds_f, home_qualifier, home_prob, home_fav)
        with col_score:
            score_disp = home_score if (home_score is not None and not pd.isna(home_score)) else ""
            if has_both_scores and home_score > away_score:
                st.markdown(f"<p style='color:#28a745;text-align:center;font-weight:bold;font-size:16px;margin:5px 0;'>{score_disp}</p>", unsafe_allow_html=True)
            else:
                st.markdown(f"<p style='text-align:center;font-weight:bold;font-size:16px;margin:5px 0;'>{score_disp}</p>", unsafe_allow_html=True)

        # Compact footer line for market outcome / draw price / pre-game fidelity (EN & FR)
        footer_parts = []
        if market_mode == "OVER_UNDER" and line_f is not None:
            if has_both_scores:
                tot = home_score + away_score
                if tot > line_f:
                    res_lbl = "Plus" if is_fr else "Over"
                elif tot < line_f:
                    res_lbl = "Moins" if is_fr else "Under"
                else:
                    res_lbl = "Égalité" if is_fr else "Push"
                footer_parts.append(f"O/U {line_f:g} • Total {tot} ({res_lbl})")
            else:
                footer_parts.append(f"O/U {line_f:g}")
        elif market_mode == "PUCK_LINE" and line_f is not None and has_both_scores:
            net = (home_score - away_score) + line_f
            if net == 0:
                footer_parts.append("Égalité" if is_fr else "Push")
            else:
                cov_team = iter_home_team if net > 0 else iter_away_team
                cov_lbl = "Couvert" if is_fr else "Cover"
                footer_parts.append(f"{cov_lbl}: {cov_team}")
        elif market_mode == "MONEY_LINE_3_WAY" and draw_odds_f is not None:
            draw_lbl = "Nul" if is_fr else "Draw"
            footer_parts.append(f"{draw_lbl} {format_odds_value(draw_odds_f)}")

        if (has_both_odds or draw_odds_f is not None) and is_pregame is not None and not pd.isna(is_pregame):
            if bool(is_pregame):
                footer_parts.append("Avant-match" if is_fr else "Pre-game")
            else:
                footer_parts.append("En direct" if is_fr else "In-game")

        if footer_parts:
            st.markdown(
                f"<p style='font-size:10px; color:#6c757d; margin:2px 0 0 0; text-align:center;'>"
                f"{' · '.join(footer_parts)}</p>",
                unsafe_allow_html=True,
            )


def render_scoreboard():
    """
    Main function to render the scoreboard interface with multi-market odds & US/CAN selector.
    """
    box_data, odds_data, available_dates = load_box_scores_and_odds()
    full_odds = load_hf_full_odds() if load_hf_full_odds is not None else None

    if box_data is None or len(available_dates) == 0:
        st.warning("No scoreboard data available. Please check data source.")
        return

    if 'current_date_idx' not in st.session_state or st.session_state.current_date_idx >= len(available_dates) or st.session_state.current_date_idx < 0:
        st.session_state.current_date_idx = 0

    is_fr = str(st.session_state.get("lang", "EN")).upper() == "FR"

    # Layout for date selector + market & region selectors
    col_prev, col_date, col_next, col_latest, col_mkt, col_reg = st.columns([0.45, 1.8, 0.45, 1.25, 1.55, 0.95])

    current_date = available_dates[st.session_state.current_date_idx]

    with col_prev:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("◀", key="prev_day"):
            if st.session_state.current_date_idx < len(available_dates) - 1:
                st.session_state.current_date_idx += 1
                st.rerun()

    with col_date:
        calendar_date = st.date_input(
            "Date" if is_fr else "Select Date",
            value=current_date,
            min_value=min(available_dates),
            max_value=max(available_dates),
            key=f"calendar_date_picker_{st.session_state.current_date_idx}",
        )
        if calendar_date != current_date:
            closest_idx = find_closest_date_idx(available_dates, calendar_date)
            if closest_idx is not None:
                st.session_state.current_date_idx = closest_idx
                st.rerun()

    with col_next:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("▶", key="next_day"):
            if st.session_state.current_date_idx > 0:
                st.session_state.current_date_idx -= 1
                st.rerun()

    with col_latest:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Derniers matchs" if is_fr else "Latest Game", key="latest_day"):
            if st.session_state.current_date_idx != 0:
                st.session_state.current_date_idx = 0
                st.rerun()

    market_options = {
        "MONEY_LINE_2_WAY": "Ligne d'argent" if is_fr else "Moneyline",
        "PUCK_LINE": "Écart (±1.5)" if is_fr else "Puck Line (±1.5)",
        "OVER_UNDER": "Plus / Moins (O/U)" if is_fr else "Over / Under",
        "MONEY_LINE_3_WAY": "3-Voies (60 min)" if is_fr else "3-Way Regulation",
    }
    with col_mkt:
        selected_market = st.selectbox(
            "Marché" if is_fr else "Odds Market",
            options=list(market_options.keys()),
            format_func=lambda k: market_options[k],
            key="sb_odds_market",
        )

    with col_reg:
        selected_region = st.selectbox(
            "Région" if is_fr else "Region",
            options=["US", "CAN"],
            key="sb_odds_region",
        )

    selected_date = available_dates[st.session_state.current_date_idx]
    daily_games = box_data[box_data['date'].dt.date == selected_date]

    if len(daily_games) == 0:
        st.info(f"No games found for {selected_date}")
        return

    # Filter full_odds cleanly for the selected market & region (fallback to legacy odds_data for ML)
    market_df = None
    draw_df = None
    if full_odds is not None and not full_odds.empty:
        reg_df = full_odds[full_odds['country'] == selected_region]
        if reg_df.empty:
            reg_df = full_odds
        market_df = reg_df[reg_df['odds_description'] == selected_market]
        if selected_market == "MONEY_LINE_3_WAY":
            draw_df = reg_df[reg_df['odds_description'] == "MONEY_LINE_3_WAY_DRAW"]

    cols_per_row = 4

    for i in range(0, len(daily_games), cols_per_row):
        cols = st.columns(cols_per_row)

        for j in range(cols_per_row):
            if i + j < len(daily_games):
                game = daily_games.iloc[i + j]
                game_id = game.get('gameid', None)

                home_odds = None
                away_odds = None
                line_val = None
                home_qual = ""
                away_qual = ""
                draw_odds = None
                is_pregame = None

                if game_id is not None:
                    odds_row = pd.DataFrame()
                    if market_df is not None and not market_df.empty:
                        odds_row = market_df[market_df['gameid'] == game_id]
                    if odds_row.empty and selected_market == "MONEY_LINE_2_WAY" and odds_data is not None:
                        odds_row = odds_data[odds_data['gameid'] == game_id]

                    if not odds_row.empty:
                        r0 = odds_row.iloc[0]
                        home_odds = r0.get('home_odds_value')
                        away_odds = r0.get('away_odds_value')
                        line_val = r0.get('line')
                        home_qual = r0.get('home_odds_qualifier', '')
                        away_qual = r0.get('away_odds_qualifier', '')
                        is_pregame = r0.get('is_pregame')

                    if draw_df is not None and not draw_df.empty:
                        d_row = draw_df[draw_df['gameid'] == game_id]
                        if not d_row.empty:
                            draw_odds = d_row.iloc[0].get('home_odds_value')

                with cols[j]:
                    create_scoreboard_card(
                        iter_home_team=game['tricode_for'],
                        iter_away_team=game['tricode_against'],
                        home_score=int(game['metric_score_for']) if pd.notna(game.get('metric_score_for')) else None,
                        away_score=int(game['metric_score_against']) if pd.notna(game.get('metric_score_against')) else None,
                        game_date=game['date'],
                        game_status=game["period_ending"],
                        home_odds=home_odds,
                        away_odds=away_odds,
                        market_mode=selected_market,
                        line=line_val,
                        home_qualifier=home_qual,
                        away_qualifier=away_qual,
                        draw_odds=draw_odds,
                        is_pregame=is_pregame,
                        is_fr=is_fr,
                    )
            else:
                with cols[j]:
                    st.write("")

def find_closest_date_idx(available_dates, target_date):
    """
    Find the index of the date closest to the target date
    """
    if not isinstance(available_dates, list):
        available_dates = available_dates.tolist()
    
    # Calculate the absolute difference between each date and the target
    date_diffs = [(abs((date - target_date).days), i) for i, date in enumerate(available_dates)]
    
    # Sort by difference and get the index of the closest date
    date_diffs.sort()
    if date_diffs:
        return date_diffs[0][1]
    return None

if __name__ == "__main__":
    # For testing the module directly
    render_scoreboard()