"""Rebuild the player-aggregated columns of {year}_box_team.csv from {year}_box_player.csv.

data_pull_box.py used to assign teamid/abbrev as 1-row Series, which tagged only the first
player of each position group, so the team-level hits/shots/blocks/giveaways/takeaways/PP goals
were sums over ~3 players (e.g. ~3 shots per game instead of ~30). The player file itself was
correct, so the team columns can be recomputed offline without re-pulling the API.
Other columns (goals, win, xg, gsax, ...) are left untouched.

Usage (from repo root):  python src/data/apinhle/repair_box_team.py [years...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BOX_DIR = Path(__file__).resolve().parents[3] / "latest" / "box"
MAP = {"hits": "hits", "powerPlayGoals": "goals_pp", "sog": "shots", "blockedShots": "shots_blocked",
       "giveaways": "poss_giveaway", "takeaways": "poss_takeaway"}


def repair(year: int) -> None:
    fp, ft = BOX_DIR / f"{year}_box_player.csv", BOX_DIR / f"{year}_box_team.csv"
    if not (fp.exists() and ft.exists()):
        print(f"{year}: missing files, skipped")
        return
    p = pd.read_csv(fp, low_memory=False)
    p = p[p["position"] != "G"] if "position" in p else p
    agg = p.groupby(["gameid", "teamloc"])[list(MAP)].sum(min_count=1).rename(columns=MAP)
    t = pd.read_csv(ft, low_memory=False)
    before = t["shots"].mean()
    key = t.set_index(["gameid", "teamloc"]).index
    new = agg.reindex(key)
    have = new["shots"].notna().to_numpy()
    cols = list(MAP.values())
    old = t.loc[have, cols].to_numpy(dtype=float)
    upd = new[cols].to_numpy(dtype=float)[have]
    changed = ~np.isclose(old, upd, equal_nan=True).all(axis=1)
    if not changed.any():
        print(f"{year}: already consistent with player files ({t['shots'].mean():.1f} shots/team-game)")
        return  # don't rewrite: keeps the working tree clean for git pull
    for c in cols:
        t.loc[have, c] = new[c].to_numpy()[have]
    t.to_csv(ft, index=False)
    print(f"{year}: shots/team-game {before:.1f} -> {t['shots'].mean():.1f}  ({changed.sum()}/{len(t)} rows repaired)")


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or sorted({int(f.name[:4]) for f in BOX_DIR.glob("*_box_team.csv")})
    for y in years:
        repair(y)
