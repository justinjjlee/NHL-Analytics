#!/usr/bin/env python3
"""
repair_box_data.py — Idempotent historical repair for *_box_player.csv and *_box_team.csv.

Fixes the historical Series-assignment bug in data_pull_box.py where `teamid = temp_team['id']`
and `teamtri = temp_team['abbrev']` assigned 1-row Series instead of scalars, causing:
  1. ~85% of rows in *_box_player.csv to have NaN for `teamid` and `abbrev`.
  2. Team aggregates in *_box_team.csv (shots, hits, goals_pp, shots_blocked, poss_giveaway,
     poss_takeaway) to sum only ~3 players per team (~3 shots/game instead of ~30).

For every season in latest/box/, this script:
  - Backfills missing `teamid` and `abbrev` in *_box_player.csv from (gameid, teamloc).
  - Re-aggregates the 6 player-to-team totals into *_box_team.csv.
  - Only rewrites files whose values actually change.

Usage:
    uv run python src/data/apinhle/repair_box_data.py
    uv run python src/data/apinhle/repair_box_data.py --seasons 2025 2026
    uv run python src/data/apinhle/repair_box_data.py --dry-run
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    from config import get_box_dir
except ImportError:
    from src.data.apinhle.config import get_box_dir


PLAYER_TO_TEAM_MAP = {
    "hits": "hits",
    "powerPlayGoals": "goals_pp",
    "sog": "shots",
    "blockedShots": "shots_blocked",
    "giveaways": "poss_giveaway",
    "takeaways": "poss_takeaway",
}


def repair_season(box_dir: Path, year: str, dry_run: bool = False) -> bool:
    player_path = box_dir / f"{year}_box_player.csv"
    team_path = box_dir / f"{year}_box_team.csv"
    if not player_path.exists() or not team_path.exists():
        return False

    df_p = pd.read_csv(player_path, low_memory=False)
    df_t = pd.read_csv(team_path, low_memory=False)

    if "gameid" not in df_p.columns or "teamloc" not in df_p.columns:
        return False

    changed_any = False

    # ── 1. Backfill NaN teamid / abbrev in *_box_player.csv ──────────────────
    orig_nan_abbrev = int(df_p["abbrev"].isna().sum()) if "abbrev" in df_p.columns else 0
    orig_nan_teamid = int(df_p["teamid"].isna().sum()) if "teamid" in df_p.columns else 0

    if orig_nan_abbrev > 0 or orig_nan_teamid > 0:
        if "teamid" in df_p.columns:
            df_p["teamid"] = df_p.groupby(["gameid", "teamloc"])["teamid"].transform("first")
        if "abbrev" in df_p.columns:
            df_p["abbrev"] = df_p.groupby(["gameid", "teamloc"])["abbrev"].transform("first")

        # Fallback: fill any remaining missing abbrev from *_box_team.csv
        if "abbrev" in df_p.columns and df_p["abbrev"].isna().any() and {"gameid", "teamloc", "team_tri"}.issubset(df_t.columns):
            tri_map = df_t.set_index(["gameid", "teamloc"])["team_tri"].to_dict()
            mask = df_p["abbrev"].isna()
            df_p.loc[mask, "abbrev"] = [
                tri_map.get((gid, loc)) for gid, loc in zip(df_p.loc[mask, "gameid"], df_p.loc[mask, "teamloc"])
            ]

        # Backfill any remaining missing teamid using abbrev -> teamid lookup
        if "teamid" in df_p.columns and "abbrev" in df_p.columns and df_p["teamid"].isna().any():
            ab_to_id = df_p.dropna(subset=["abbrev", "teamid"]).groupby("abbrev")["teamid"].first().to_dict()
            mask = df_p["teamid"].isna()
            df_p.loc[mask, "teamid"] = df_p.loc[mask, "abbrev"].map(ab_to_id)

        new_nan_abbrev = int(df_p["abbrev"].isna().sum()) if "abbrev" in df_p.columns else 0
        new_nan_teamid = int(df_p["teamid"].isna().sum()) if "teamid" in df_p.columns else 0

        if new_nan_abbrev != orig_nan_abbrev or new_nan_teamid != orig_nan_teamid:
            changed_any = True
            print(
                f"  [{year}] box_player: abbrev NaNs {orig_nan_abbrev:,} -> {new_nan_abbrev:,} | "
                f"teamid NaNs {orig_nan_teamid:,} -> {new_nan_teamid:,}"
            )
            if not dry_run:
                df_p.to_csv(player_path, index=False)

    # ── 2. Re-aggregate 6 player-to-team totals in *_box_team.csv ────────────
    avail_src = [c for c in PLAYER_TO_TEAM_MAP if c in df_p.columns and PLAYER_TO_TEAM_MAP[c] in df_t.columns]
    if avail_src and {"gameid", "teamloc"}.issubset(df_t.columns):
        agg_df = (
            df_p.groupby(["gameid", "teamloc"], as_index=False)[avail_src]
            .sum(min_count=1)
            .rename(columns=PLAYER_TO_TEAM_MAP)
        )
        dest_cols = [PLAYER_TO_TEAM_MAP[c] for c in avail_src]

        merged = df_t[["gameid", "teamloc"]].merge(agg_df, on=["gameid", "teamloc"], how="left")

        team_changed = False
        old_mean_shots = float(df_t["shots"].mean()) if "shots" in df_t.columns else np.nan
        for col in dest_cols:
            new_vals = merged[col].fillna(df_t[col])
            # Compare numerically to avoid spurious rewrites
            old_num = pd.to_numeric(df_t[col], errors="coerce").fillna(0.0)
            new_num = pd.to_numeric(new_vals, errors="coerce").fillna(0.0)
            if not np.allclose(old_num.values, new_num.values, atol=1e-6):
                team_changed = True
                # Preserve integer-like formatting when clean integers
                if np.all(np.isclose(new_num.values, np.round(new_num.values))):
                    df_t[col] = np.round(new_num).astype(int)
                else:
                    df_t[col] = new_vals

        if team_changed:
            changed_any = True
            new_mean_shots = float(df_t["shots"].mean()) if "shots" in df_t.columns else np.nan
            new_mean_hits = float(df_t["hits"].mean()) if "hits" in df_t.columns else np.nan
            new_mean_blocks = float(df_t["shots_blocked"].mean()) if "shots_blocked" in df_t.columns else np.nan
            print(
                f"  [{year}] box_team:   mean_shots {old_mean_shots:.2f} -> {new_mean_shots:.2f} | "
                f"mean_hits={new_mean_hits:.2f} | mean_blocks={new_mean_blocks:.2f}"
            )
            if not dry_run:
                df_t.to_csv(team_path, index=False)

    return changed_any


def repair_all(box_dir: Path, seasons: Optional[List[int]] = None, dry_run: bool = False) -> List[str]:
    if seasons:
        years = [str(y) for y in seasons]
    else:
        years = sorted(
            os.path.basename(p).split("_")[0]
            for p in glob.glob(str(box_dir / "*_box_team.csv"))
        )

    modified_years: List[str] = []
    for yr in years:
        if repair_season(box_dir, yr, dry_run=dry_run):
            modified_years.append(yr)
    return modified_years


def main():
    parser = argparse.ArgumentParser(description="Repair historical *_box_player.csv and *_box_team.csv aggregates.")
    parser.add_argument("--seasons", nargs="+", type=int, default=None, help="Specific season start years to repair.")
    parser.add_argument("--dry-run", action="store_true", help="Report what would change without rewriting files.")
    args = parser.parse_args()

    box_dir = Path(get_box_dir())
    print(f"Scanning box score files in: {box_dir} (dry_run={args.dry_run})")
    modified = repair_all(box_dir, seasons=args.seasons, dry_run=args.dry_run)
    print(f"Done. Seasons {'requiring repair' if args.dry_run else 'repaired'}: {modified}")


if __name__ == "__main__":
    main()
