"""Rebuild latest/box/<season>_odds_<country>.csv with line qualifiers and correct 3-way prices.

Old CSVs dropped the O/U line and puck-line side, and many MONEY_LINE_3_WAY rows hold the draw price
(see odds_parse.py). The raw snapshots in the matching .json still have everything, but most have no
timestamp, so each CSV row is matched to the snapshot whose prices it carries. Timestamps, start times
and the pre-game/in-game choice already made in the CSV are kept as they are.

Run from the repo root:  python src/data/apinhle/repair_odds.py [--dry-run]
"""
import argparse
import glob
import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odds_parse import COLUMNS, DRAW, game_rows  # noqa: E402


def _key(v):
    try:
        return round(float(v), 1)
    except (TypeError, ValueError):
        return None


def repair(csv_path, json_path):
    df = pd.read_csv(csv_path)
    snaps = {}
    with open(json_path) as f:
        for g in json.load(f):
            snaps.setdefault(g.get("gameId"), []).append({r["odds_description"]: r for r in game_rows(g)})

    out, stats = [], {"rows": len(df), "matched": 0, "draw_fixed": 0, "unmatched": 0}
    for gid, rows in df.groupby("gameid", sort=False):
        cands = snaps.get(gid, [])

        def matches(s, desc, hv, av):
            for d in ([desc, DRAW] if desc == "MONEY_LINE_3_WAY" else [desc]):
                r = s.get(d)
                if r and (_key(r["home_odds_value"]), _key(r["away_odds_value"])) == (hv, av):
                    return d
            return None

        # Rank snapshots by how many of this game's CSV rows they reproduce (rows usually share one snapshot)
        keys = [(r.odds_description, _key(r.home_odds_value), _key(r.away_odds_value)) for r in rows.itertuples()]
        cands = sorted(cands, key=lambda s: -sum(matches(s, *k) is not None for k in keys))
        for r, k in zip(rows.to_dict("records"), keys):
            hit = next(((s, d) for s in cands for d in [matches(s, *k)] if d), None)
            if hit is None:
                stats["unmatched"] += 1
                out.append({**{c: r.get(c, math.nan) for c in COLUMNS}, "source": r.get("source", "nhl")})
                continue
            s, d = hit
            stats["matched"] += 1
            keep = {c: r.get(c) for c in ("lastUpdatedUTC", "startTimeUTC", "bettingPartner", "gameType")}
            keep["source"] = r.get("source", "nhl")
            new = [s[d]]
            if r["odds_description"] == "MONEY_LINE_3_WAY":
                if d == DRAW:
                    stats["draw_fixed"] += 1
                new = [s[x] for x in ("MONEY_LINE_3_WAY", DRAW) if x in s]
            for n in new:
                out.append({**{c: n.get(c, math.nan) for c in COLUMNS}, **keep})
    # rows from ESPN / The Odds API (odds_sources.py) have no raw JSON: kept as they are, unmatched
    res = pd.DataFrame(out, columns=COLUMNS + ["source"])
    res = res.drop_duplicates(["gameid", "odds_description", "bettingPartner"], keep="first")
    return res, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--box", default="latest/box")
    a = ap.parse_args()
    for csv_path in sorted(glob.glob(os.path.join(a.box, "*_odds_*.csv"))):
        json_path = csv_path[:-4] + ".json"
        if not os.path.exists(json_path):
            print(f"skip {csv_path}: no raw json")
            continue
        res, st = repair(csv_path, json_path)
        print(os.path.basename(csv_path), st, "->", len(res), "rows")
        if not a.dry_run:
            res.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
