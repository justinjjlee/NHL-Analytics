"""Backfill opening / closing odds from OddsPapi's free historical endpoint (see oddspapi.py).

Uses 1 request per /fixtures call (one per date range); /historical-odds is free but needs ~5.5 s between
calls, so a season of games takes about 1.5 hours. Safe to stop and re-run: games whose closing prices are
stored are skipped (latest/box/oddspapi_fixtures.csv).

Usage (from the repo root; key from ODDSPAPI_KEY or .env):
  python src/data/apinhle/backfill_oddspapi.py --from 2026-02-01 --to 2026-12-04
  python src/data/apinhle/backfill_oddspapi.py --from 2026-11-01 --to 2026-11-03 --box-dir /tmp/copy --limit 3
"""
import argparse
import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oddspapi as O  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def seasons_for(d0: date, d1: date) -> list:
    first = d0.year if d0.month >= 8 else d0.year - 1
    last = d1.year if d1.month >= 8 else d1.year - 1
    return list(range(first, last + 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", required=True)
    ap.add_argument("--books", default=",".join(O.BOOKS))
    ap.add_argument("--box-dir", default=str(ROOT / "latest" / "box"))
    ap.add_argument("--limit", type=int, default=None, help="at most this many games (testing)")
    a = ap.parse_args(argv)

    key = O.load_key(ROOT)
    if not key:
        sys.exit("ODDSPAPI_KEY is not set (environment or repo-root .env)")
    c = O.Client(key)
    used, cap = c.usage()
    print(f"OddsPapi plan: {used}/{cap} requests used this period")

    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1)
    box = Path(a.box_dir)
    games = O.box_games(box, seasons_for(d0, d1))
    fixtures = c.get("fixtures", tournamentId=O.TOURNAMENT, **{"from": a.d0, "to": a.d1}) or []
    fixtures = [f for f in fixtures if f.get("statusName") == "Finished"]
    reg = O.register_fixtures(box / "oddspapi_fixtures.csv", fixtures, games)
    print(f"{len(fixtures)} finished OddsPapi fixtures, {len(reg)} matched to NHL games in the registry")

    t0 = datetime.now(timezone.utc)
    n = O.store_closing(c, box, games, books=tuple(a.books.split(",")), limit=a.limit)
    mins = (datetime.now(timezone.utc) - t0).total_seconds() / 60
    print(f"Stored closing prices for {n} games in {mins:.0f} min. Requests used: {c.usage()[0]}/{cap}")


if __name__ == "__main__":
    main()
