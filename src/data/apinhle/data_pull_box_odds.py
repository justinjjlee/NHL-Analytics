# %%
'''
    Pull odds data provided by api-web.nhle.com

    https://api-web.nhle.com/v1/partner-game/US/now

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
from odds_parse import COLUMNS, dedup_pregame_odds, game_rows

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


# For each Canada and United States market
for iter_country in ['US', 'CA']:

    r = requests.get(url=f'https://api-web.nhle.com/v1/partner-game/{iter_country}/now', timeout=20)
    data = r.json()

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

        # Append raw JSON snapshots with snapshot metadata for reproducible future repairs
        for iter_game in data.get("games", []):
            stamped_game = dict(iter_game)
            stamped_game["lastUpdatedUTC"] = last_updated
            stamped_game["bettingPartner"] = partner_name
            exist_json.append(stamped_game)

        # Save the data
        df.to_csv(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.csv", index=False)
        with open(f"{BETTING_DIR}/{iter_year}_odds_{iter_country}.json", "w") as f:
            json.dump(exist_json, f)

        print(f"Odds data for {iter_country} on {datetime.datetime.today()} saved successfully.")
    else:
        print("No data available at this time.")
print("au revoir.")
