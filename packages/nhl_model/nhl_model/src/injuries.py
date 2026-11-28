"""Current injury list from ESPN (no API key), with NHL tricodes.

Not a model feature: there is no pre-game injury history to train on, and a backtest of the best
case (actual game-day lineups) improved log loss by only ~0.001. It is shown on the predictions page
so a large model-vs-market gap can be checked against news the model does not see.
"""
import pandas as pd

from .http import get_session
from .starters import ESPN_TO_NHL

ESPN_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"


def parse_injuries(data: dict) -> pd.DataFrame:
    rows = []
    for team in data.get("injuries", []):
        for i in team.get("injuries", []):
            a = i.get("athlete", {})
            ab = (a.get("team") or {}).get("abbreviation")
            det = i.get("details") or {}
            rows.append({
                "team": ESPN_TO_NHL.get(ab, ab),
                "player": a.get("displayName"),
                "position": (a.get("position") or {}).get("abbreviation"),
                "status": i.get("status"),
                "injury": det.get("type"),
                "return_date": det.get("returnDate"),
                "updated": i.get("date"),
                "comment": i.get("shortComment"),
            })
    return pd.DataFrame(rows, columns=["team", "player", "position", "status", "injury", "return_date", "updated", "comment"])


def fetch_injuries(timeout: float = 20.0) -> pd.DataFrame:
    r = get_session().get(ESPN_INJURIES, timeout=timeout)
    r.raise_for_status()
    return parse_injuries(r.json())
