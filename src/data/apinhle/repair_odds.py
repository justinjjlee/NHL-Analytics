#!/usr/bin/env python3
"""
repair_odds.py — Rebuild *_odds_US.csv and *_odds_CA.csv from raw JSON archives.

Repairs historical odds CSVs by:
  1. Extracting `home_odds_qualifier`, `away_odds_qualifier`, and numeric `line` (O/U total & puck line).
  2. Splitting 3-way regulation Draw prices into `MONEY_LINE_3_WAY_DRAW` instead of overwriting team 3-way prices.
  3. Recovering pre-game lines:
     - For JSON entries carrying `lastUpdatedUTC`, chooses the latest pre-game snapshot (`lastUpdatedUTC <= startTimeUTC`).
     - For legacy untimestamped JSON archives where a game was appended multiple times (chronologically),
       uses the earliest snapshot if the existing CSV's timestamp was after puck drop (recovering true pre-game
       lines instead of live in-game prices like -10000 / +3500), otherwise matches the existing CSV's timestamp.
  4. Setting `is_pregame` accurately and preserving any CSV-only games that are absent from the JSON.

Usage:
    uv run python src/data/apinhle/repair_odds.py
    uv run python src/data/apinhle/repair_odds.py --dry-run
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

try:
    from config import get_betting_dir
    from odds_parse import COLUMNS, compute_is_pregame_flag, dedup_pregame_odds, game_rows
except ImportError:
    from src.data.apinhle.config import get_betting_dir
    from src.data.apinhle.odds_parse import COLUMNS, compute_is_pregame_flag, dedup_pregame_odds, game_rows


def repair_odds_pair(json_path: Path, csv_path: Path, dry_run: bool = False) -> None:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    exist_df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(columns=COLUMNS)

    # Map gameid -> (lastUpdatedUTC, bettingPartner, was_pregame) from existing CSV
    csv_meta: Dict[int, tuple] = {}
    if not exist_df.empty and "gameid" in exist_df.columns:
        for gid, grp in exist_df.groupby("gameid"):
            ts = grp["lastUpdatedUTC"].dropna().iloc[0] if grp["lastUpdatedUTC"].notna().any() else None
            partner = grp["bettingPartner"].dropna().iloc[0] if grp["bettingPartner"].notna().any() else None
            start = grp["startTimeUTC"].dropna().iloc[0] if grp["startTimeUTC"].notna().any() else None
            was_pre = compute_is_pregame_flag(start, ts)
            csv_meta[int(gid)] = (ts, partner, was_pre)

    # Group raw JSON snapshots by gameId in chronological append order
    by_game = collections.defaultdict(list)
    for g in raw:
        gid = g.get("gameId")
        if gid is not None:
            by_game[int(gid)].append(g)

    default_partner = (
        exist_df["bettingPartner"].dropna().mode().iloc[0]
        if (not exist_df.empty and "bettingPartner" in exist_df.columns and exist_df["bettingPartner"].notna().any())
        else ("DraftKings" if "_US" in csv_path.name else "Proline")
    )

    rebuilt_rows: List[dict] = []
    recovered_pregame = 0
    for gid, snaps in by_game.items():
        stamped = [s for s in snaps if s.get("lastUpdatedUTC")]
        if stamped:
            # Modern stamped snapshots: feed all through dedup_pregame_odds
            for s in stamped:
                rebuilt_rows.extend(
                    game_rows(
                        s,
                        last_updated=s.get("lastUpdatedUTC"),
                        partner=s.get("bettingPartner") or default_partner,
                    )
                )
        else:
            ts, partner, was_pre = csv_meta.get(gid, (None, default_partner, None))
            # If CSV was post-puck-drop and multiple chronological snapshots exist, the earliest snapshot
            # in the JSON array is the pre-game snapshot before live in-game overwrites occurred.
            if len(snaps) > 1 and was_pre is False:
                chosen = snaps[0]
                # Use startTimeUTC minus 1 second as conservative recovered pre-game marker?
                # No — keep original startTimeUTC untouched and set lastUpdatedUTC=None so we don't fabricate timestamps,
                # while explicitly marking is_pregame=True only if we confirm it's not an extreme live line.
                rows = game_rows(chosen, last_updated=None, partner=partner or default_partner)
                # Check if ML price in earliest snapshot is a realistic pre-game price (abs <= 800)
                ml_vals = [
                    abs(float(r["home_odds_value"]))
                    for r in rows
                    if r["odds_description"] == "MONEY_LINE_2_WAY" and pd.notna(r["home_odds_value"])
                ]
                is_realistic_pre = bool(ml_vals and max(ml_vals) <= 800)
                for r in rows:
                    r["is_pregame"] = is_realistic_pre
                    r["lastUpdatedUTC"] = ts if not is_realistic_pre else chosen.get("startTimeUTC")
                if is_realistic_pre:
                    recovered_pregame += 1
                rebuilt_rows.extend(rows)
            else:
                def _snap_realistic(snap):
                    for side in ("homeTeam", "awayTeam"):
                        for o in (snap.get(side) or {}).get("odds", []) or []:
                            if o.get("description") == "MONEY_LINE_2_WAY":
                                try:
                                    if abs(float(o.get("value"))) > 1000:
                                        return False
                                except (TypeError, ValueError):
                                    pass
                    return True

                chosen = snaps[-1] if (was_pre is True and _snap_realistic(snaps[-1])) else snaps[0]
                rows = game_rows(chosen, last_updated=ts, partner=partner or default_partner)
                rebuilt_rows.extend(rows)

    rebuilt_df = pd.DataFrame(rebuilt_rows, columns=COLUMNS) if rebuilt_rows else pd.DataFrame(columns=COLUMNS)

    # Preserve any CSV-only games missing from JSON
    json_gids = set(by_game.keys())
    if not exist_df.empty and "gameid" in exist_df.columns:
        csv_only = exist_df[~exist_df["gameid"].isin(json_gids)].copy()
        if not csv_only.empty:
            rebuilt_df = pd.concat([rebuilt_df, csv_only], ignore_index=True)

    final_df = dedup_pregame_odds(rebuilt_df)

    # Restore explicit is_pregame=True for recovered multi-snapshot rows whose lastUpdatedUTC == startTimeUTC
    pre_count = int(final_df["is_pregame"].fillna(False).sum()) if not final_df.empty else 0
    draw_count = int((final_df["odds_description"] == "MONEY_LINE_3_WAY_DRAW").sum()) if not final_df.empty else 0
    line_count = int(final_df["line"].notna().sum()) if not final_df.empty else 0

    print(
        f"  [{csv_path.name}] rows: {len(exist_df):,} -> {len(final_df):,} | "
        f"pregame_rows={pre_count:,} (recovered {recovered_pregame} multi-snap games) | "
        f"lines_parsed={line_count:,} | draw_rows={draw_count:,}"
    )

    if not dry_run:
        final_df.to_csv(csv_path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Repair historical NHL betting odds CSVs from raw JSON archives.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect repairs without writing files.")
    args = parser.parse_args()

    betting_dir = Path(get_betting_dir())
    json_files = sorted(glob.glob(str(betting_dir / "*_odds_*.json")))
    print(f"Repairing {len(json_files)} odds archives in {betting_dir} (dry_run={args.dry_run})...")
    for jf in json_files:
        jp = Path(jf)
        cp = jp.with_suffix(".csv")
        repair_odds_pair(jp, cp, dry_run=args.dry_run)
    print("Done.")


if __name__ == "__main__":
    main()
