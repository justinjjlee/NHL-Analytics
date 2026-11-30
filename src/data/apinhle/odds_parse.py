"""
odds_parse.py — Shared parser and pre-game deduplicator for NHL API partner odds.

Used by:
  - src/data/apinhle/data_pull_box_odds.py (live daily ingestion)
  - src/data/apinhle/repair_odds.py (backfilling 2025/2026 CSVs from raw JSON archives)

Key improvements over legacy flat json_normalize:
  1. Preserves `home_odds_qualifier` and `away_odds_qualifier` (e.g. 'O6.5', 'U6.5', '-1.5', '+1.5')
     and parses numeric `line` (total goals for OVER_UNDER, home handicap for PUCK_LINE).
  2. Separates 3-way regulation draw prices (`qualifier == 'Draw'`) into `MONEY_LINE_3_WAY_DRAW`
     instead of colliding with team `MONEY_LINE_3_WAY` rows during merges.
  3. Computes `is_pregame` (`lastUpdatedUTC <= startTimeUTC`) and prioritizes the latest pre-game
     closing snapshot during deduplication so in-game live odds never overwrite closing lines.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pandas as pd

DRAW_MARKET = "MONEY_LINE_3_WAY_DRAW"

COLUMNS: List[str] = [
    "gameType",
    "gameid",
    "homeTeam.id",
    "homeTeam.abbrev",
    "awayTeam.id",
    "awayTeam.abbrev",
    "odds_description",
    "home_odds_value",
    "away_odds_value",
    "bettingPartner",
    "startTimeUTC",
    "lastUpdatedUTC",
    "home_odds_qualifier",
    "away_odds_qualifier",
    "line",
    "is_pregame",
]


def _parse_side_odds(odds_list: Optional[List[Dict[str, Any]]]) -> Dict[str, tuple]:
    """Map market description -> (value, qualifier) for one side, splitting 3-way Draw."""
    out: Dict[str, tuple] = {}
    for entry in odds_list or []:
        desc = entry.get("description")
        if not desc:
            continue
        qual = str(entry.get("qualifier") or "").strip()
        if desc == "MONEY_LINE_3_WAY" and qual.lower() == "draw":
            desc = DRAW_MARKET
        out.setdefault(desc, (entry.get("value"), qual))
    return out


def _parse_numeric_line(val: Any) -> float:
    if val is None:
        return math.nan
    s = str(val).strip().lstrip("OUou")
    if not s:
        return math.nan
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def compute_market_line(desc: str, home_q: str, away_q: str) -> float:
    """Return numeric total for OVER_UNDER or home handicap for PUCK_LINE."""
    if desc == "OVER_UNDER":
        return _parse_numeric_line(home_q or away_q)
    if desc == "PUCK_LINE":
        h = _parse_numeric_line(home_q)
        if not math.isnan(h):
            return h
        a = _parse_numeric_line(away_q)
        return -a if not math.isnan(a) else math.nan
    return math.nan


def compute_is_pregame_flag(start_utc: Any, updated_utc: Any) -> Optional[bool]:
    ts_start = pd.to_datetime(start_utc, utc=True, errors="coerce")
    ts_upd = pd.to_datetime(updated_utc, utc=True, errors="coerce")
    if pd.isna(ts_start) or pd.isna(ts_upd):
        return None
    return bool(ts_upd <= ts_start)


def game_rows(
    game: Dict[str, Any],
    last_updated: Optional[str] = None,
    partner: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Flatten one raw NHL partner-game JSON dict into one row per market."""
    home = game.get("homeTeam") or {}
    away = game.get("awayTeam") or {}
    hs = _parse_side_odds(home.get("odds"))
    as_ = _parse_side_odds(away.get("odds"))

    start_utc = game.get("startTimeUTC")
    upd_utc = last_updated or game.get("lastUpdatedUTC")
    partner_name = partner or game.get("bettingPartner")
    pregame_flag = compute_is_pregame_flag(start_utc, upd_utc)

    rows: List[Dict[str, Any]] = []
    for desc in sorted(hs.keys() & as_.keys()):
        (hv, hq), (av, aq) = hs[desc], as_[desc]
        rows.append(
            {
                "gameType": game.get("gameType"),
                "gameid": game.get("gameId"),
                "homeTeam.id": home.get("id"),
                "homeTeam.abbrev": home.get("abbrev"),
                "awayTeam.id": away.get("id"),
                "awayTeam.abbrev": away.get("abbrev"),
                "odds_description": desc,
                "home_odds_value": hv,
                "away_odds_value": av,
                "bettingPartner": partner_name,
                "startTimeUTC": start_utc,
                "lastUpdatedUTC": upd_utc,
                "home_odds_qualifier": hq,
                "away_odds_qualifier": aq,
                "line": compute_market_line(desc, hq, aq),
                "is_pregame": pregame_flag,
            }
        )
    return rows


def dedup_pregame_odds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one record per (gameid, odds_description, bettingPartner):
      1. Prefer pre-game snapshots (lastUpdatedUTC <= startTimeUTC).
      2. Among pre-game snapshots, keep the latest one (closest to puck drop / closing line).
      3. Prefer rows that have populated qualifier/line metadata when timestamps tie.
      4. Fall back to post-puck-drop snapshot only if no pre-game snapshot exists.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)

    out = df.copy()
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = math.nan if col == "line" else None

    ts_start = pd.to_datetime(out["startTimeUTC"], utc=True, errors="coerce")
    ts_upd = pd.to_datetime(out["lastUpdatedUTC"], utc=True, errors="coerce")
    pregame_series = (ts_upd <= ts_start) & ts_start.notna() & ts_upd.notna()

    # Sanity guard: NHL pre-game 2-way moneylines never exceed ±1000; extreme values (e.g. -50000 / +7500)
    # indicate a live in-game price even if the NHL API reported a shifted startTimeUTC.
    ml_mask = out["odds_description"] == "MONEY_LINE_2_WAY"
    h_abs = pd.to_numeric(out["home_odds_value"], errors="coerce").abs()
    a_abs = pd.to_numeric(out["away_odds_value"], errors="coerce").abs()
    extreme_ml = ml_mask & ((h_abs > 1000) | (a_abs > 1000))
    if extreme_ml.any():
        bad_pairs = set(
            zip(out.loc[extreme_ml, "gameid"], out.loc[extreme_ml, "lastUpdatedUTC"].astype(str))
        )
        is_bad_snap = pd.Series(
            [(g, str(t)) in bad_pairs for g, t in zip(out["gameid"], out["lastUpdatedUTC"])],
            index=out.index,
        )
        pregame_series = pregame_series & (~is_bad_snap)

    out["is_pregame"] = pregame_series

    has_meta = (
        out["line"].notna()
        | out["home_odds_qualifier"].fillna("").astype(str).str.strip().ne("")
    )
    out["_sort_pregame"] = pregame_series.astype(int)
    out["_sort_ts"] = ts_upd.fillna(pd.Timestamp("1970-01-01", tz="UTC"))
    out["_sort_meta"] = has_meta.astype(int)

    out = (
        out.sort_values(
            by=["gameid", "_sort_pregame", "_sort_ts", "_sort_meta", "odds_description"],
            ascending=[True, False, False, False, True],
        )
        .drop_duplicates(subset=["gameid", "odds_description", "bettingPartner"], keep="first")
        .drop(columns=["_sort_pregame", "_sort_ts", "_sort_meta"])
        .reset_index(drop=True)
    )

    ordered = [c for c in COLUMNS if c in out.columns]
    extra = [c for c in out.columns if c not in ordered]
    return out[ordered + extra]
