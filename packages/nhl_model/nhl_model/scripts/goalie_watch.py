"""Check starting goalies every 30 minutes until the last game of the slate starts.

Each check fetches Daily Faceoff + ESPN probables (src/starters.fetch_probables) for the games that
have not started. If any goalie or status differs from what the current predictions file used, it
re-runs predict_tomorrow.py for the slate. That also refreshes the DraftKings line and appends to the
CLV log. Games already under way keep their last pre-game row (predict_tomorrow.freeze_started).

State for the dashboard goes to outputs/goalie_watch.json (last/next check, recent changes).

Usage (from the repo root):
  python packages/nhl_model/nhl_model/scripts/goalie_watch.py                 # today (Eastern), every 30 min
  python packages/nhl_model/nhl_model/scripts/goalie_watch.py --interval 15 --date 2026-11-29
  python packages/nhl_model/nhl_model/scripts/goalie_watch.py --once          # a single check
run_local.ps1 starts it in the background (disable with -NoGoalieWatch).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PKG))
from src.data import fetch_schedule  # noqa: E402
from src.starters import fetch_probables, name_key  # noqa: E402

LOCAL_TZ = "America/New_York"
OUT = REPO / "outputs"
STATE = OUT / "goalie_watch.json"
PREDICT = PKG / "scripts" / "predict_tomorrow.py"


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def slate_games(day: str) -> pd.DataFrame:
    """Games on the Eastern date `day` (late games start after midnight UTC, so fetch two days)."""
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    g = fetch_schedule(day, nxt)
    if g is None or g.empty:
        return pd.DataFrame(columns=["game_pk", "game_date", "home_team", "away_team"])
    g["game_date"] = pd.to_datetime(g["game_date"], utc=True)
    local = g["game_date"].dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
    return g[local == day].sort_values("game_date").reset_index(drop=True)


def signature(rows) -> dict:
    """(home, away, side) -> (name key, status) for comparison across checks."""
    return {(r["home_team"], r["away_team"], r["side"]): (name_key(r["goalie_name"]), r["status"]) for r in rows}


def from_probables(p: pd.DataFrame, games: pd.DataFrame) -> dict:
    keys = set(zip(games["home_team"], games["away_team"]))
    return signature([r for r in p.to_dict("records") if (r["home_team"], r["away_team"]) in keys])


def from_predictions(path: Path, games: pd.DataFrame) -> dict:
    """What the current predictions file used, for the same games (projected starters have no name)."""
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    d = d[d["game_pk"].isin(games["game_pk"])]
    rows = []
    for r in d.to_dict("records"):
        for side in ("home", "away"):
            name = r.get(f"goalie_name_{side}")
            rows.append({"home_team": r["home_team"], "away_team": r["away_team"], "side": side,
                         "goalie_name": name if isinstance(name, str) else None,
                         "status": r.get(f"goalie_source_{side}")})
    return signature(rows)


def describe(old: dict, new: dict, old_names: dict, new_names: dict) -> list:
    """Readable lines for every (game, side) whose goalie or status changed."""
    out = []
    for k, (nk, status) in new.items():
        prev = old.get(k)
        if prev == (nk, status):
            continue
        home, away, side = k
        was = f"{old_names.get(k) or 'TBD'} ({prev[1]})" if prev else "nothing"
        out.append(f"{away} @ {home}: {home if side == 'home' else away} {was} -> {new_names.get(k)} ({status})")
    return out


def run_predictions(day: str) -> tuple:
    out = OUT / f"predictions_{day}.csv"
    r = subprocess.run([sys.executable, "-W", "ignore", str(PREDICT), "--date", day, "--out", str(out)],
                       cwd=str(REPO), capture_output=True, text=True, timeout=1200)
    tail = (r.stdout or "").strip().splitlines()[-1:] + ((r.stderr or "").strip().splitlines()[-3:] if r.returncode else [])
    return r.returncode == 0, " | ".join(tail)


def write_state(state: dict) -> None:
    OUT.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2, default=str))


def check(day: str, baseline: dict | None, state: dict, force: bool = False) -> tuple:
    """One check. Returns (new baseline, games still to start)."""
    games = slate_games(day)
    pending = games[games["game_date"] > _now()]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if pending.empty:
        return baseline, pending
    pred_path = OUT / f"predictions_{day}.csv"
    if baseline is None:
        baseline = from_predictions(pred_path, pending)
    try:
        probables = fetch_probables(pd.Timestamp(day))
    except Exception as exc:
        print(f"[{stamp}] goalie fetch failed: {exc}", flush=True)
        state.update(last_check=stamp, last_error=str(exc))
        return baseline, pending
    new = from_probables(probables, pending)
    new_names = {(r["home_team"], r["away_team"], r["side"]): r["goalie_name"] for r in probables.to_dict("records")}
    old_names = {}
    if pred_path.exists():
        for r in pd.read_csv(pred_path).to_dict("records"):
            for side in ("home", "away"):
                n = r.get(f"goalie_name_{side}")
                old_names[(r["home_team"], r["away_team"], side)] = n if isinstance(n, str) else None
    changes = describe({k: v for k, v in baseline.items() if k in new}, new, old_names, new_names)
    confirmed = sum(1 for _, s in new.values() if s == "Confirmed")
    print(f"[{stamp}] {len(pending)} games to start, {confirmed}/{len(new)} goalies confirmed, "
          f"{len(changes)} change(s)", flush=True)
    for c in changes:
        print("   ", c, flush=True)
    state.update(last_check=stamp, games_pending=int(len(pending)), confirmed=confirmed, slots=len(new),
                 last_error=None)
    if changes or force or not pred_path.exists():
        ok, msg = run_predictions(day)
        print(f"    re-ran predictions: {'ok' if ok else 'FAILED'} {msg}", flush=True)
        state.setdefault("changes", [])
        state["changes"] = ([{"utc": stamp, "change": c} for c in changes] + state["changes"])[:30]
        state.update(last_run=stamp, last_run_ok=ok)
        if ok:
            baseline = {**baseline, **new}
    return baseline, pending


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="Eastern date YYYY-MM-DD (default: today)")
    ap.add_argument("--interval", type=float, default=30, help="minutes between checks (default 30)")
    ap.add_argument("--once", action="store_true", help="one check, then exit")
    ap.add_argument("--force", action="store_true", help="re-run predictions on the first check even if unchanged")
    args = ap.parse_args(argv)
    day = args.date or pd.Timestamp.now(tz=LOCAL_TZ).strftime("%Y-%m-%d")
    state = {"date": day, "interval_min": args.interval, "started_utc": _now().isoformat(), "running": True,
             "pid": os.getpid()}
    if STATE.exists():
        try:
            prev = json.loads(STATE.read_text())
            if prev.get("date") == day:
                state["changes"] = prev.get("changes", [])
        except Exception:
            pass
    baseline, force = None, args.force
    try:
        while True:
            baseline, pending = check(day, baseline, state, force=force)
            force = False
            if pending.empty:
                print(f"All games on {day} have started; goalie watch done.", flush=True)
                break
            if args.once:
                break
            last_start = pending["game_date"].max()
            nxt = min(_now() + pd.Timedelta(minutes=args.interval), last_start - pd.Timedelta(minutes=2))
            nxt = max(nxt, _now() + pd.Timedelta(minutes=1))
            state.update(next_check=nxt.isoformat(), last_start=last_start.isoformat())
            write_state(state)
            time.sleep(max((nxt - _now()).total_seconds(), 0))
    finally:
        state.update(running=False, next_check=None)
        write_state(state)


if __name__ == "__main__":
    main()
