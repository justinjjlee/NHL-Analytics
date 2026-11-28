import requests
import logging
from .http import get_session
import pandas as pd
from datetime import datetime
from typing import Optional
from .apisports import fetch_schedule_from_api_sports
from .nhl_api import fetch_schedule_nhle

# ESPN scoreboard endpoint (no API key required). Fallback only: ESPN uses its own event ids, so
# its games can't be matched to box-score stats (shots, goalies); team codes are mapped to NHL tricodes.
ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"


def fetch_schedule(start_date: str, end_date: str) -> pd.DataFrame:
    # NHLe (api-web.nhle.com) is the primary source. statsapi.web.nhl.com was retired in 2023.
    try:
        data = fetch_schedule_nhle(start_date, end_date)
        if data is None:
            logging.warning("NHLe schedule unavailable; falling back to ESPN")
            return fetch_schedule_espn(start_date, end_date)
        rows = []
        for date_block in data.get("dates", []):
            for game in date_block.get("games", []):
                pk = game.get("gamePk")
                game_date = game.get("gameDate")
                status = game.get("status", {}).get("detailedState")
                teams = game.get("teams", {})
                away = teams.get("away", {})
                home = teams.get("home", {})
                away_team = away.get("team", {}).get("name")
                home_team = home.get("team", {}).get("name")
                away_id = away.get("team", {}).get("id")
                home_id = home.get("team", {}).get("id")
                away_score = away.get("score")
                home_score = home.get("score")
                rows.append({
                    "game_pk": pk,
                    "game_date": datetime.fromisoformat(game_date.replace('Z', '+00:00')),
                    "status": status,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_score": home_score,
                    "away_score": away_score,
                    "game_type": game.get("gameType"),
                    "period_ending": game.get("periodEnding"),
                })
        df = pd.DataFrame(rows)
        if df.empty:
            # NHLe reachable but returned nothing usable -> try ESPN rather than silently training on nothing
            return fetch_schedule_espn(start_date, end_date)
        return df
    except Exception:
        # Fall back to ESPN scoreboard API if NHL API fails
        return fetch_schedule_espn(start_date, end_date)


def fetch_schedule_espn(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch schedule using ESPN scoreboard endpoint for each date in range.

    ESPN scoreboard returns data per date; to cover a range we'll iterate dates.
    This endpoint doesn't require an API key and is fairly stable.
    """
    s = pd.to_datetime(start_date).normalize()
    e = pd.to_datetime(end_date).normalize()
    rows = []
    cur = s
    while cur <= e:
        datestr = cur.strftime("%Y%m%d")
        try:
            # If user configured api-sports schedule endpoint, try it first
            api_resp = fetch_schedule_from_api_sports({"date": datestr})
            events = None
            if api_resp is not None:
                # Try common container keys
                if isinstance(api_resp, dict) and api_resp.get("events"):
                    events = api_resp.get("events")
                elif isinstance(api_resp, dict) and api_resp.get("response"):
                    events = api_resp.get("response")
                elif isinstance(api_resp, dict) and api_resp.get("data"):
                    events = api_resp.get("data")
                elif isinstance(api_resp, list):
                    events = api_resp
                # If we couldn't find an events list, log and fall back to ESPN
                if events is None:
                    logging.warning("api-sports schedule response did not contain an events/response/data list; falling back to ESPN for %s", datestr)
            if events is None:
                session = get_session()
                resp = session.get(ESPN_SCOREBOARD, params={"dates": datestr}, timeout=30)
                if resp.status_code == 401:
                    logging.error("401 Unauthorized when fetching ESPN scoreboard for date %s", datestr)
                    resp.raise_for_status()
                data = resp.json()
                events = data.get("events", [])

            for event in events:
                competitions = event.get("competitions", [])
                if not competitions:
                    continue
                comp = competitions[0]
                status = comp.get("status", {}).get("type", {}).get("description")
                competitors = comp.get("competitors", [])
                home = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home or not away:
                    continue
                # NHL tricodes (not display names) so ESPN rows line up with latest/box history
                from .starters import ESPN_TO_NHL
                ab = lambda c: ESPN_TO_NHL.get(c.get("team", {}).get("abbreviation"), c.get("team", {}).get("abbreviation"))
                home_team, away_team = ab(home), ab(away)
                done = comp.get("status", {}).get("type", {}).get("completed", False)
                # ESPN reports 0-0 for games not yet played; only trust scores of completed games
                home_score = home.get("score") if done else None
                away_score = away.get("score") if done else None
                game_pk = event.get("id")
                game_date = event.get("date")
                rows.append({
                    "game_pk": int(game_pk) if game_pk is not None else None,
                    "game_date": datetime.fromisoformat(game_date.replace('Z', '+00:00')),
                    "status": status,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_team_id": None,
                    "away_team_id": None,
                    "home_score": int(home_score) if home_score not in (None, "") else None,
                    "away_score": int(away_score) if away_score not in (None, "") else None,
                })
        except requests.HTTPError as e:
            logging.exception("HTTP error when fetching ESPN scoreboard for date %s: %s", datestr, e)
        except Exception as e:
            # log and continue to next date
            logging.exception("Unexpected error when fetching ESPN scoreboard for date %s: %s", datestr, e)
        cur = cur + pd.Timedelta(days=1)

    return pd.DataFrame(rows)


def load_box_games(box_dir, first: int = 2013, last: int = 2100) -> pd.DataFrame:
    """Completed games from the repo's latest/box/<season>_box.csv files (2013 onward)."""
    from pathlib import Path

    frames = []
    for f in sorted(Path(box_dir).glob("*_box.csv")):
        y = int(f.name[:4])
        if not first <= y <= last:
            continue
        b = pd.read_csv(f)
        frames.append(pd.DataFrame({
            "game_pk": b["gameid"], "season": y, "game_type": b["gameid"] // 10000 % 100,
            "game_date": pd.to_datetime(b["time_start"], utc=True),
            "home_team": b["tricode_for"], "away_team": b["tricode_against"],
            "home_score": b["metric_score_for"], "away_score": b["metric_score_against"],
        }))
    if not frames:
        return pd.DataFrame(columns=["game_pk", "season", "game_type", "game_date", "home_team", "away_team",
                                     "home_score", "away_score"])
    return pd.concat(frames, ignore_index=True)


def combine_history(box_games: pd.DataFrame, api_games: pd.DataFrame) -> pd.DataFrame:
    """Box-score history plus the API schedule. The API wins where both have a game (fresher scores,
    and it has the unplayed games). Season is recomputed for every row so the two sources agree."""
    from .features import infer_season

    api = api_games.copy()
    api["game_date"] = pd.to_datetime(api["game_date"], utc=True)
    hist = box_games[~box_games["game_pk"].isin(api["game_pk"])]
    df = pd.concat([hist, api], ignore_index=True)
    df["season"] = infer_season(df["game_date"])
    if "game_type" in df:
        df["game_type"] = df["game_type"].fillna(df["game_pk"].astype("int64") // 10000 % 100)
    return df.drop_duplicates("game_pk", keep="last")
