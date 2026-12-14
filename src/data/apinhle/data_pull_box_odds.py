# %%
'''
    Pull odds data provided by api-web.nhle.com

    https://api-web.nhle.com/v1/partner-game/US/now

    The data is only available in real time, thus require constant tracking

    NOTE:
        Depending on when you pull the data, the odds may change
'''

import sys
import pandas as pd
import numpy as np
import requests
import time
import datetime
import json
from config import get_betting_dir
from odds_parse import COLUMNS, dedup_pregame_odds, game_rows

BETTING_DIR = get_betting_dir()


def fetch_odds_json(
    country: str,
    max_retries: int = 5,
    timeout: tuple = (10, 30),
    base_delay: float = 3.0,
):
    """Fetch partner odds JSON with retry and exponential backoff."""
    url = f"https://api-web.nhle.com/v1/partner-game/{country}/now"
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url=url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                wait = base_delay * (2 ** attempt)
                print(
                    f"[{country}] Retry {attempt + 1}/{max_retries - 1} for {url} "
                    f"after error ({exc}); sleeping {wait:.0f}s..."
                )
                time.sleep(wait)
    print(f"::warning::Failed to fetch odds for {country} after {max_retries} attempts: {last_err}")
    return None


# Get current date
yr_now = datetime.datetime.today().year
mo_now = datetime.datetime.today().month

# Select starting year for season to pull.
#   Until the following season starts, always pull the current/past year
if mo_now < 8:  # Season starts in October, but pre-season results can be saved for future reference
    # Then the season starts in the previous calendar year
    iter_year = yr_now - 1
else:
    iter_year = yr_now
# %% Pull data

countries = ['US', 'CA']
failed_countries = []

# For each Canada and United States market
for iter_country in countries:

    data = fetch_odds_json(iter_country)
    if data is None:
        failed_countries.append(iter_country)
        continue

    # %% Process data
    # One row per (game, market): preserves O/U & puck-line qualifiers/lines and splits 3-way Draw.
    last_updated = data.get("lastUpdatedUTC")
    partner_name = (data.get("bettingPartner") or {}).get("name")
    rows = [
        row
        for g in data.get("games", [])
        for row in game_rows(g, last_updated=last_updated, partner=partner_name)
    ]

    if rows:
        final_df = pd.DataFrame(rows, columns=COLUMNS)

        try:
            # Load existing real-time tracking file
            exist_df = pd.read_csv(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.csv")
            # Load json file
            with open(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.json", "r") as f:
                exist_json = json.load(f)
        except Exception:
            # new season starts
            exist_df = pd.DataFrame(columns=COLUMNS)
            exist_json = []

        # Append and deduplicate keeping the latest PRE-GAME snapshot (closest to closing line).
        # Post-puck-drop live snapshots only survive if no pre-game snapshot exists.
        df = pd.concat([exist_df, final_df], axis=0, ignore_index=True)
        df = dedup_pregame_odds(df)

        # Append raw JSON snapshots with snapshot metadata for reproducible future repairs,
        # skipping exact (gameId, lastUpdatedUTC) duplicates so extra daily pulls don't bloat JSON.
        seen_snapshots = {
            (g.get("gameId"), g.get("lastUpdatedUTC"))
            for g in exist_json
            if isinstance(g, dict)
        }
        for iter_game in data.get("games", []):
            key = (iter_game.get("gameId"), last_updated)
            if key in seen_snapshots:
                continue
            stamped_game = dict(iter_game)
            stamped_game["lastUpdatedUTC"] = last_updated
            stamped_game["bettingPartner"] = partner_name
            exist_json.append(stamped_game)
            seen_snapshots.add(key)

        # Save the data
        df.to_csv(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.csv", index=False)
        with open(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.json", "w") as f:
            json.dump(exist_json, f)

        print(f"Odds data for {iter_country} on {datetime.datetime.today()} saved successfully.")
    else:
        print(f"No data available for {iter_country} at this time.")

if len(failed_countries) == len(countries):
    print(f"ERROR: All odds markets failed to fetch ({failed_countries}).")
    sys.exit(1)

print("au revoir.")
