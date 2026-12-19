# %%
'''
    Pull odds data provided by api-web.nhle.com, plus ESPN and The Odds API for the games it lacks

    https://api-web.nhle.com/v1/partner-game/US/now   (DraftKings; CA = FanDuel)
    ESPN scoreboard (DraftKings), The Odds API (DraftKings, FanDuel; needs THE_ODDS_API_KEY),
    OddsPapi (DraftKings, Pinnacle lines and props, plus free closing prices; needs ODDSPAPI_KEY; oddspapi.py)

    The data is only available in real time, thus require constant tracking

    NOTE:
        Depending on when you pull the data, the odds may change
'''

import pandas as pd
import numpy as np
import requests
import time
import datetime
import json 
from config import get_betting_dir
from zoneinfo import ZoneInfo
from odds_parse import COLUMNS, game_rows
from odds_sources import SOURCE_COLUMNS, espn_rows, fetch_odds_api, fetch_schedule
import oddspapi
from oddspapi import merge_odds
import os

BETTING_DIR = get_betting_dir()

# Get current date
yr_now = datetime.datetime.today().year
mo_now = datetime.datetime.today().month

# Select starting year for season to pull.
#   Until the following season starts, always pull the current/past eyar
if mo_now < 8: # Season starts on October, but pre-season results can be saved. for future reference
    # Then the season marks starts in the previous calendar year
    iter_year = yr_now - 1
else:
    iter_year = yr_now
# %% Pull data
# The NHL feed only switches to the next slate around 7 pm ET the evening before and often lists only part
# of it, so ESPN (DraftKings, no key) and The Odds API (DraftKings + FanDuel, THE_ODDS_API_KEY) fill the
# gaps. Same partner names and schema, so the dedupe below keeps the latest pre-game price per game and
# market whichever source it came from; `source` says which (see odds_sources.py).
rows_by_country = {'US': [], 'CA': []}
raw_by_country = {}

for iter_country in ['US', 'CA']:
    try:
        r = requests.get(url=f'https://api-web.nhle.com/v1/partner-game/{iter_country}/now', timeout=30)
        data = r.json()
    except Exception as exc:
        print(f"NHL feed {iter_country} failed: {exc}")
        continue
    raw_by_country[iter_country] = data
    # One row per (game, market). odds_parse keeps the line (O6.5, -1.5) and separates the 3-way draw price.
    rows_by_country[iter_country] += [
        {**row, 'source': 'nhl'} for g in data.get('games', [])
        for row in game_rows(g, last_updated=data.get('lastUpdatedUTC'),
                             partner=(data.get('bettingPartner') or {}).get('name'))]

today_et = datetime.datetime.now(ZoneInfo('America/New_York')).date()
days = [str(today_et), str(today_et + datetime.timedelta(days=1))]
try:
    schedule = fetch_schedule(days[0])
except Exception as exc:
    print(f"NHL schedule failed ({exc}); only the NHL feed is used")
    schedule = []
if schedule:
    try:
        espn = espn_rows(days, schedule)
        rows_by_country['US'] += espn
        print(f"ESPN: {len(espn)} rows")
    except Exception as exc:
        print(f"ESPN odds failed: {exc}")
    try:
        extra, remaining = fetch_odds_api(schedule)
        for c, rr in extra.items():
            rows_by_country[c] += rr
        if extra or remaining is not None:
            print(f"The Odds API: {sum(len(v) for v in extra.values())} rows, {remaining} credits left")
    except Exception as exc:
        print(f"The Odds API failed: {exc}")

for iter_country in ['US', 'CA']:
    rows = rows_by_country[iter_country]
    data = raw_by_country.get(iter_country) or {'games': []}
    if not rows:
        print(f"No {iter_country} odds available at this time.")
        continue
    # Keep one record per game/market/partner: the latest PRE-GAME snapshot (closest to the closing line).
    # A snapshot taken after puck drop is an in-game price that already reflects the score, so it only
    # survives when no pre-game snapshot exists. (Previously the newest snapshot always won, and runs
    # triggered during games overwrote ~56% of 2026-27 pre-game lines with in-game prices.)
    merge_odds(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.csv", rows)

    # Raw NHL-feed snapshots, timestamped so pre-game vs in-game prices can be told apart later
    json_path = f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.json"
    try:
        with open(json_path, "r") as f:
            exist_json = json.load(f)
    except Exception:
        exist_json = []
    for iter_game in data['games']:
        iter_game['lastUpdatedUTC'] = data.get('lastUpdatedUTC')
        iter_game['bettingPartner'] = (data.get('bettingPartner') or {}).get('name')
        exist_json.append(iter_game)
    with open(json_path, "w") as f:
        json.dump(exist_json, f)
    print(f"Odds data for {iter_country} on {datetime.datetime.today()} saved successfully.")

# %% OddsPapi (ODDSPAPI_KEY): live DraftKings + Pinnacle lines and props, and closing prices of finished games
# Live: 1 request per book, at most once every ODDSPAPI_LIVE_GAP_HOURS (default 4, ~3 runs a day with this
# workflow's schedule = ~186 requests a month for 2 books, inside the free 250), and never within
# ODDSPAPI_RESERVE requests of the plan's limit. Closing prices come from /historical-odds, which is free.
op_key = oddspapi.load_key()
if op_key:
    op = oddspapi.Client(op_key)
    state_path = f"{BETTING_DIR}/oddspapi_state.json"
    try:
        with open(state_path) as f:
            state = json.load(f)
    except Exception:
        state = {}
    now = datetime.datetime.now(datetime.timezone.utc)
    gap = float(os.environ.get("ODDSPAPI_LIVE_GAP_HOURS") or 4)
    reserve = int(os.environ.get("ODDSPAPI_RESERVE") or 10)
    books = tuple((os.environ.get("ODDSPAPI_LIVE_BOOKS") or "draftkings,pinnacle").split(","))
    last = state.get("last_live_utc")
    due = last is None or (now - datetime.datetime.fromisoformat(last.replace("Z", "+00:00"))).total_seconds() >= gap * 3600
    try:
        used, cap = op.usage()
        if not due:
            print(f"OddsPapi live: skipped (last pull {last}, every {gap:g} h)")
        elif used is not None and cap is not None and used + len(books) > cap - reserve:
            print(f"OddsPapi live: skipped, {used}/{cap} requests used (reserve {reserve})")
        elif schedule:
            n = oddspapi.pull_live(op, BETTING_DIR, schedule, books)
            state["last_live_utc"] = oddspapi.utc_stamp(now)
            print(f"OddsPapi live: games priced per book {n}; requests used {used + len(books)}/{cap}")
    except Exception as exc:
        print(f"OddsPapi live failed: {exc}")
    try:
        games = oddspapi.box_games(BETTING_DIR, [iter_year - 1, iter_year]) + schedule
        n = oddspapi.store_closing(op, BETTING_DIR, games, limit=int(os.environ.get("ODDSPAPI_CLOSING_MAX") or 40))
        print(f"OddsPapi closing lines stored for {n} finished game(s)")
    except Exception as exc:
        print(f"OddsPapi closing failed: {exc}")
    with open(state_path, "w") as f:
        json.dump(state, f)
print("au revoir.")
