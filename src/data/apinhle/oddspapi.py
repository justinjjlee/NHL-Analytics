"""OddsPapi (https://oddspapi.io, API v4) for NHL odds: game lines from DraftKings, FanDuel and Pinnacle,
and DraftKings / Pinnacle player-prop lines, both live and historical (opening and closing prices).

Free plan, as tested on 2026-12-05:
  * 250 requests a month. /odds-by-tournaments returns every upcoming NHL game for one bookmaker in one
    request; /fixtures costs 1; /account and /historical-odds are free.
  * /historical-odds holds every price change, from about January 2026 (Pinnacle and FanDuel game lines;
    DraftKings in full and player props from the 2026 playoffs on). Calls need ~5 s between them.
  * Historical props identify players only by an OddsPapi id. Live responses carry the name, so every
    live pull adds to oddspapi_players.csv and older rows resolve once a player has been seen live.

Written to latest/box (same schema and dedupe as the NHL feed, source = "oddspapi"):
  <season>_odds_US.csv        DraftKings game lines
  <season>_odds_CA.csv        FanDuel game lines (the CA partner feed is FanDuel)
  <season>_odds_pinnacle.csv  Pinnacle game lines (own file: consumers read one book per file)
  <season>_prop_odds.csv      over/under player props: opening and closing prices per book/player/line
  oddspapi_players.csv        OddsPapi player id -> name
  oddspapi_fixtures.csv       OddsPapi fixture -> NHL gameid, and whether its closing prices are stored

Terms: OddsPapi does not allow redistributing its data as a standalone product. The files stay in this
repository's data folder for the model; do not publish them as a dataset.

The key comes from ODDSPAPI_KEY or the repo-root .env (never logged; request errors are redacted).
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from odds_sources import SOURCE_COLUMNS, row, utc_stamp

BASE = "https://api.oddspapi.io/v4"
REF = json.loads((Path(__file__).with_name("oddspapi_ref.json")).read_text(encoding="utf-8"))
TOURNAMENT = REF["tournament_id"]
TEAMS = REF["teams"]                 # participantId -> NHL tricode
MARKETS = REF["markets"]             # marketId -> {kind, line, outcomes{outcomeId: name}}
BOOKS = {"draftkings": ("DraftKings", "US"), "fanduel": ("FanDuel", "CA"), "pinnacle": ("Pinnacle", "pinnacle")}
PROP_BOOKS = ("draftkings", "pinnacle")
PROP_COLUMNS = ["gameid", "startTimeUTC", "bettingPartner", "op_player_id", "player_name", "stat", "line",
                "over_open", "under_open", "over_close", "under_close", "open_utc", "close_utc", "source"]
PROP_KEY = ["gameid", "bettingPartner", "op_player_id", "stat", "line"]
MATCH_HOURS = 18


# ── client ──────────────────────────────────────────────────────────────────────────────────────

def load_key(root: Path | None = None) -> str | None:
    key = os.environ.get("ODDSPAPI_KEY")
    if key:
        return key.strip()
    env = (root or Path(__file__).resolve().parents[3]) / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("ODDSPAPI_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


class Client:
    """Paced GET with rate-limit retries. Errors never include the key (it is a query parameter)."""

    def __init__(self, key: str, gap: float = 1.2, hist_gap: float = 5.5, session=None):
        self.key, self.gap, self.hist_gap = key, gap, hist_gap
        self.s = session or requests.Session()
        self._last = 0.0

    def get(self, path: str, **params):
        gap = self.hist_gap if path == "historical-odds" else self.gap
        for _ in range(8):
            wait = gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.s.get(f"{BASE}/{path}", params={"apiKey": self.key, **params}, timeout=120)
            except requests.RequestException as exc:  # the exception text contains the URL, so the key
                raise RuntimeError(f"OddsPapi /{path}: {type(exc).__name__}") from None
            finally:
                self._last = time.time()
            try:
                body = r.json()
            except ValueError:
                body = None
            err = body.get("error") if isinstance(body, dict) else None
            if r.status_code == 429 or (err and "rate" in str(err.get("message", "")).lower()):
                time.sleep((err or {}).get("retryMs", 5000) / 1000 + 0.5)
                continue
            if r.status_code == 404:
                return None
            if r.status_code != 200 or err:
                msg = (err or {}).get("message") or r.text[:200].replace(self.key, "<key>")
                raise RuntimeError(f"OddsPapi /{path} -> {r.status_code}: {msg}")
            return body
        raise RuntimeError(f"OddsPapi /{path}: still rate limited")

    def usage(self) -> tuple:
        """(requests used, request limit) on the current plan; /account is free."""
        sub = (self.get("account") or {}).get("subscriptions", [{}])[0]
        return sub.get("request_count"), sub.get("request_limit")


# ── games ───────────────────────────────────────────────────────────────────────────────────────

def _t(s):
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def box_games(box_dir: Path, seasons) -> list:
    """Played NHL games from latest/box/<season>_box.csv (tricode_for is the home team)."""
    out = []
    for y in seasons:
        f = Path(box_dir) / f"{y}_box.csv"
        if not f.exists():
            continue
        b = pd.read_csv(f, usecols=["gameid", "time_start", "tricode_for", "id_for", "tricode_against",
                                    "id_against"])
        out += [{"gameid": int(r.gameid), "gameType": int(r.gameid) // 10000 % 100, "start": r.time_start,
                 "home": r.tricode_for, "away": r.tricode_against, "home_id": r.id_for, "away_id": r.id_against}
                for r in b.itertuples()]
    return out


def season_of(gameid: int) -> int:
    return int(gameid) // 1000000


def match_fixture(fx: dict, games: list) -> tuple:
    """(NHL game, swapped) for an OddsPapi fixture; swapped = OddsPapi's participant1 is the away team."""
    t1, t2 = TEAMS.get(str(fx.get("participant1Id"))), TEAMS.get(str(fx.get("participant2Id")))
    start = _t(fx.get("startTime"))
    if not (t1 and t2 and start):
        return None, False
    for g in games:
        gs = _t(g["start"])
        if {g["home"], g["away"]} == {t1, t2} and gs and abs(gs - start) <= timedelta(hours=MATCH_HOURS):
            return g, g["home"] != t1
    return None, False


# ── prices ──────────────────────────────────────────────────────────────────────────────────────

def american(dec) -> float:
    try:
        d = float(dec)
    except (TypeError, ValueError):
        return math.nan
    if not d > 1:
        return math.nan
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def live_prices(markets: dict) -> tuple:
    """Live /odds markets -> ({(mid, oid, pid): {"close": (price, t)}}, {pid: name})."""
    prices, names = {}, {}
    for mid, m in (markets or {}).items():
        if mid not in MARKETS or m.get("marketActive") is False:
            continue
        for oid, o in (m.get("outcomes") or {}).items():
            for pid, p in (o.get("players") or {}).items():
                if p.get("playerName") and pid != "0":
                    names[pid] = p["playerName"]
                if p.get("active") and p.get("price"):
                    prices[(mid, oid, pid)] = {"open": None,
                                               "close": (p["price"], p.get("bookmakerChangedAt") or p.get("changedAt"))}
    return prices, names


def hist_prices(markets: dict, start: datetime) -> dict:
    """Historical markets -> {(mid, oid, pid): {"open": (price, t), "close": (price, t)}}, pre-game only:
    open = first active snapshot, close = last active snapshot at or before the start."""
    out = {}
    for mid, m in (markets or {}).items():
        if mid not in MARKETS:
            continue
        for oid, o in (m.get("outcomes") or {}).items():
            for pid, snaps in (o.get("players") or {}).items():
                pre = [s for s in snaps or [] if s.get("active") and s.get("price") and _t(s.get("createdAt"))
                       and _t(s["createdAt"]) <= start]
                if pre:
                    out[(mid, oid, pid)] = {"open": (pre[0]["price"], pre[0]["createdAt"]),
                                            "close": (pre[-1]["price"], pre[-1]["createdAt"])}
    return out


def _side(mid, name):
    return next((oid for oid, n in MARKETS[mid]["outcomes"].items() if n == name), None)


def _fair_gap(p1, p2) -> float:
    """How far a two-way price pair is from even (no-vig)."""
    a, b = 1 / p1, 1 / p2
    return abs(a / (a + b) - 0.5)


def _latest(*ts) -> str:
    """utc stamp of the latest of several timestamps (None when none parse)."""
    t = [x for x in map(_t, ts) if x]
    return utc_stamp(max(t)) if t else None


def game_rows(game: dict, swapped: bool, book: str, prices: dict) -> list:
    """Closing (or live) game lines for one book in the stored odds schema."""
    partner = BOOKS[book][0]
    rows = []
    cl = lambda mid, oid: (prices.get((mid, oid, "0")) or {}).get("close")

    def add(desc, home, away, hq=None, aq=None):
        if swapped:
            home, away = away, home
        rows.append(row(game, desc, american(home[0]), american(away[0]), hq, aq, partner, game["start"],
                        _latest(home[1], away[1]), "oddspapi"))

    by_kind = {}
    for mid in {k[0] for k in prices}:
        by_kind.setdefault(MARKETS[mid]["kind"], []).append(mid)
    for mid in by_kind.get("ML", []):
        a, b = cl(mid, _side(mid, "1")), cl(mid, _side(mid, "2"))
        if a and b:
            add("MONEY_LINE_2_WAY", a, b)
    for mid in by_kind.get("ML3", []):
        a, b, x = cl(mid, _side(mid, "1")), cl(mid, _side(mid, "2")), cl(mid, _side(mid, "X"))
        if a and b:
            add("MONEY_LINE_3_WAY", a, b)
        if x:
            add("MONEY_LINE_3_WAY_DRAW", x, x, "Draw", "Draw")
    tots = [(mid, cl(mid, _side(mid, "Over")), cl(mid, _side(mid, "Under"))) for mid in by_kind.get("TOTAL", [])]
    tots = [t for t in tots if t[1] and t[2]]
    if tots:
        mid, o, u = min(tots, key=lambda t: _fair_gap(t[1][0], t[2][0]))
        L = float(MARKETS[mid]["line"])
        # odds_parse convention: home side = Over, away side = Under (no home/away swap for totals)
        rows.append(row(game, "OVER_UNDER", american(o[0]), american(u[0]), f"O{L:g}", f"U{L:g}", partner,
                        game["start"], _latest(o[1], u[1]), "oddspapi"))
    sps = [(mid, cl(mid, _side(mid, "1")), cl(mid, _side(mid, "2"))) for mid in by_kind.get("SPREAD", [])
           if abs(abs(float(MARKETS[mid]["line"])) - 1.5) < 1e-9]
    sps = [s for s in sps if s[1] and s[2]]
    if sps:
        mid, a, b = min(sps, key=lambda s: _fair_gap(s[1][0], s[2][0]))
        L = float(MARKETS[mid]["line"])        # participant1's handicap
        home, away, hl = (b, a, -L) if swapped else (a, b, L)
        rows.append(row(game, "PUCK_LINE", american(home[0]), american(away[0]), f"{hl:+g}", f"{-hl:+g}", partner,
                        game["start"], _latest(a[1], b[1]), "oddspapi"))
    return rows


def display_name(name: str) -> str:
    """'McAvoy, Charlie' -> 'Charlie McAvoy'."""
    if isinstance(name, str) and "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        return f"{first} {last}".strip()
    return name


def prop_rows(game: dict, book: str, prices: dict, names: dict) -> list:
    partner, rows, seen = BOOKS[book][0], [], set()
    for (mid, oid, pid) in prices:
        kind = MARKETS[mid]["kind"]
        if not kind.startswith("PROP:") or pid == "0" or (mid, pid) in seen:
            continue
        seen.add((mid, pid))
        o = prices.get((mid, _side(mid, "Over"), pid), {})
        u = prices.get((mid, _side(mid, "Under"), pid), {})
        if not (o.get("close") or u.get("close")):
            continue
        pr = lambda d, k: american(d[k][0]) if d.get(k) else math.nan
        tm = [x for x in ((o.get("close") or (None, None))[1], (u.get("close") or (None, None))[1]) if x]
        to = [x for x in ((o.get("open") or (None, None))[1], (u.get("open") or (None, None))[1]) if x]
        rows.append({"gameid": game["gameid"], "startTimeUTC": utc_stamp(_t(game["start"])), "bettingPartner": partner,
                     "op_player_id": str(pid), "player_name": display_name(names.get(pid)), "stat": kind[5:],
                     "line": float(MARKETS[mid]["line"]), "over_open": pr(o, "open"), "under_open": pr(u, "open"),
                     "over_close": pr(o, "close"), "under_close": pr(u, "close"),
                     "open_utc": utc_stamp(min(t for t in map(_t, to) if t)) if any(map(_t, to)) else None,
                     "close_utc": _latest(*tm), "source": "oddspapi"})
    return rows


# ── storage ─────────────────────────────────────────────────────────────────────────────────────

def odds_path(box_dir: Path, season: int, file_key: str) -> Path:
    return Path(box_dir) / f"{season}_odds_{file_key}.csv"


def merge_odds(path: Path, rows) -> pd.DataFrame:
    """Add rows to a stored odds CSV, keeping per (gameid, market, partner) the latest PRE-GAME price
    (an in-game price survives only when no pre-game one exists). Same rule as data_pull_box_odds.py."""
    new = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path, low_memory=False)
        if "source" not in old:
            old["source"] = "nhl"
        df = pd.concat([old, new], ignore_index=True) if len(new) else old
    else:
        df = new
    df["pregame"] = (pd.to_datetime(df["lastUpdatedUTC"], utc=True, errors="coerce")
                     <= pd.to_datetime(df["startTimeUTC"], utc=True, errors="coerce"))
    df["_t"] = pd.to_datetime(df["lastUpdatedUTC"], utc=True, errors="coerce")
    df = (df.sort_values(["gameid", "pregame", "_t", "odds_description"], ascending=[True, False, False, False])
            .drop_duplicates(["gameid", "odds_description", "bettingPartner"], keep="first")
            .drop(columns=["pregame", "_t"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def merge_props(path: Path, rows) -> pd.DataFrame:
    """Per (game, book, player, stat, line): the latest pre-game close, and the earliest open seen."""
    new = pd.DataFrame(rows, columns=PROP_COLUMNS)
    path = Path(path)
    parts = ([pd.read_csv(path, dtype={"op_player_id": str})] if path.exists() else []) + ([new] if len(new) else [])
    df = pd.concat(parts, ignore_index=True) if parts else new
    if df.empty:
        return df
    df["op_player_id"] = df["op_player_id"].astype(str)
    ct = pd.to_datetime(df["close_utc"], utc=True, errors="coerce")
    df["_pre"] = ct <= pd.to_datetime(df["startTimeUTC"], utc=True, errors="coerce")
    df["_ct"] = ct
    best = df.sort_values(["_pre", "_ct"], ascending=False).drop_duplicates(PROP_KEY, keep="first")
    df["_ot"] = pd.to_datetime(df["open_utc"], utc=True, errors="coerce")
    opens = (df.dropna(subset=["_ot"]).sort_values("_ot").drop_duplicates(PROP_KEY, keep="first")
               [PROP_KEY + ["over_open", "under_open", "open_utc"]])
    best = best.drop(columns=["over_open", "under_open", "open_utc"]).merge(opens, on=PROP_KEY, how="left")
    names = df.dropna(subset=["player_name"]).drop_duplicates("op_player_id", keep="last") \
        .set_index("op_player_id")["player_name"]
    best["player_name"] = best["player_name"].astype(object).where(best["player_name"].notna(),
                                                                    best["op_player_id"].map(names))
    out = best[PROP_COLUMNS].sort_values(["gameid", "bettingPartner", "stat", "op_player_id", "line"])
    out.to_csv(path, index=False)
    return out


def merge_players(path: Path, names: dict, seen_utc: str) -> pd.DataFrame:
    new = pd.DataFrame({"op_player_id": [str(k) for k in names], "player_name": [display_name(v) for v in names.values()],
                        "last_seen_utc": seen_utc})
    path = Path(path)
    df = pd.concat([pd.read_csv(path, dtype={"op_player_id": str}), new]) if path.exists() else new
    df = df.drop_duplicates("op_player_id", keep="last").sort_values("op_player_id")
    df.to_csv(path, index=False)
    return df


FIXTURE_COLUMNS = ["fixtureId", "gameid", "swapped", "startTimeUTC", "closing_stored_utc"]


def load_fixtures(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"fixtureId": str}) if Path(path).exists() else pd.DataFrame(columns=FIXTURE_COLUMNS)


def register_fixtures(path: Path, fixtures: list, games: list) -> pd.DataFrame:
    """Record OddsPapi fixtures matched to NHL games (kept: whether closing prices are already stored)."""
    reg = load_fixtures(path)
    rows = []
    for fx in fixtures:
        g, sw = match_fixture(fx, games)
        if g:
            start = fx.get("trueStartTime") or fx.get("startTime")
            rows.append({"fixtureId": fx["fixtureId"], "gameid": g["gameid"], "swapped": sw,
                         "startTimeUTC": utc_stamp(_t(start)), "closing_stored_utc": None})
    if rows:
        new = pd.DataFrame(rows)
        keep = reg.set_index("fixtureId")["closing_stored_utc"] if len(reg) else pd.Series(dtype=object)
        new["closing_stored_utc"] = new["fixtureId"].map(keep)
        reg = pd.concat([reg[~reg["fixtureId"].isin(new["fixtureId"])], new], ignore_index=True)
        # a game's real start replaces the scheduled one once known
        reg = reg.drop_duplicates("fixtureId", keep="last").sort_values("startTimeUTC")
        reg[FIXTURE_COLUMNS].to_csv(path, index=False)
    return reg


def _write(box_dir: Path, game_rows_by_key: dict, props: list):
    for (season, file_key), rr in game_rows_by_key.items():
        if rr:
            merge_odds(odds_path(box_dir, season, file_key), rr)
    by_season = {}
    for r in props:
        by_season.setdefault(season_of(r["gameid"]), []).append(r)
    for season, rr in by_season.items():
        merge_props(Path(box_dir) / f"{season}_prop_odds.csv", rr)


# ── jobs ────────────────────────────────────────────────────────────────────────────────────────

def store_closing(client: Client, box_dir: Path, games: list, books=tuple(BOOKS), limit: int | None = None,
                  batch: int = 10, now: datetime | None = None, log=print) -> int:
    """Fetch /historical-odds (free) for registered fixtures that have finished and whose closing
    prices are not stored yet; write game lines and props. Returns the number of games stored."""
    box_dir = Path(box_dir)
    reg_path = box_dir / "oddspapi_fixtures.csv"
    reg = load_fixtures(reg_path)
    reg["closing_stored_utc"] = reg["closing_stored_utc"].astype(object)
    now = now or datetime.now(timezone.utc)
    start = pd.to_datetime(reg["startTimeUTC"], utc=True, errors="coerce")
    todo = reg[reg["closing_stored_utc"].isna() & (start < now - timedelta(hours=4))]
    if limit:
        todo = todo.head(limit)
    by_id = {g["gameid"]: g for g in games}
    done, pending, props, n = [], {}, [], 0
    for i, r in enumerate(todo.itertuples(), 1):
        g = by_id.get(int(r.gameid))
        if g is None:
            continue
        # the actual puck drop (registry) as the start: closing prices can move after the scheduled time
        g = dict(g, start=r.startTimeUTC)
        h = client.get("historical-odds", fixtureId=r.fixtureId, bookmakers=",".join(books))
        st = _t(r.startTimeUTC)
        for book, v in ((h or {}).get("bookmakers") or {}).items():
            if book not in BOOKS:
                continue
            pr = hist_prices(v.get("markets"), st)
            pending.setdefault((season_of(g["gameid"]), BOOKS[book][1]), []).extend(
                game_rows(g, bool(r.swapped), book, pr))
            if book in PROP_BOOKS:
                props += prop_rows(g, book, pr, {})
        done.append(r.fixtureId)
        n += 1
        if i % batch == 0 or i == len(todo):
            _write(box_dir, pending, props)
            reg.loc[reg["fixtureId"].isin(done), "closing_stored_utc"] = utc_stamp()
            reg[FIXTURE_COLUMNS].to_csv(reg_path, index=False)
            log(f"  OddsPapi closing lines: {i}/{len(todo)} games")
            pending, props, done = {}, [], []
    return n


def pull_live(client: Client, box_dir: Path, schedule: list, books=PROP_BOOKS) -> dict:
    """One /odds-by-tournaments request per book (all upcoming NHL games): current game lines and
    props, player names, and the fixture registry. Returns {book: games priced}."""
    box_dir, now = Path(box_dir), utc_stamp()
    pending, props, names, fixtures, out = {}, [], {}, [], {}
    for book in books:
        data = client.get("odds-by-tournaments", tournamentIds=TOURNAMENT, bookmaker=book) or []
        n = 0
        for fx in data:
            g, sw = match_fixture(fx, schedule)
            fixtures.append(fx)
            bo = (fx.get("bookmakerOdds") or {}).get(book)
            if g is None or not bo:
                continue
            pr, nm = live_prices(bo.get("markets"))
            names.update(nm)
            pending.setdefault((season_of(g["gameid"]), BOOKS[book][1]), []).extend(game_rows(g, sw, book, pr))
            props += prop_rows(g, book, pr, nm)
            n += 1
        out[book] = n
    _write(box_dir, pending, props)
    if names:
        merge_players(box_dir / "oddspapi_players.csv", names, now)
    register_fixtures(box_dir / "oddspapi_fixtures.csv", fixtures, schedule)
    return out
