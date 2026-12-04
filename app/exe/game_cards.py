"""Game cards for the Model Predictions page: projected score, win-probability bar, fair odds vs the
posted price, total, goalies, data timestamps.

Pure functions that return HTML (rendered with st.html), so they can be tested without Streamlit.
Colours are translucent and text inherits the theme colour, so the cards work in light and dark themes.

Prices: only DraftKings for now (NHL partner feed). `book_prices()` is the single place to add more books
(e.g. an odds API) later; the card shows the best price across whatever it returns.
"""
from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TEAMS: Dict[str, Tuple[str, str]] = {
    "ANA": ("Anaheim", "Ducks"), "BOS": ("Boston", "Bruins"), "BUF": ("Buffalo", "Sabres"),
    "CAR": ("Carolina", "Hurricanes"), "CBJ": ("Columbus", "Blue Jackets"), "CGY": ("Calgary", "Flames"),
    "CHI": ("Chicago", "Blackhawks"), "COL": ("Colorado", "Avalanche"), "DAL": ("Dallas", "Stars"),
    "DET": ("Detroit", "Red Wings"), "EDM": ("Edmonton", "Oilers"), "FLA": ("Florida", "Panthers"),
    "LAK": ("Los Angeles", "Kings"), "MIN": ("Minnesota", "Wild"), "MTL": ("Montréal", "Canadiens"),
    "NJD": ("New Jersey", "Devils"), "NSH": ("Nashville", "Predators"), "NYI": ("New York", "Islanders"),
    "NYR": ("New York", "Rangers"), "OTT": ("Ottawa", "Senators"), "PHI": ("Philadelphia", "Flyers"),
    "PIT": ("Pittsburgh", "Penguins"), "SEA": ("Seattle", "Kraken"), "SJS": ("San Jose", "Sharks"),
    "STL": ("St. Louis", "Blues"), "TBL": ("Tampa Bay", "Lightning"), "TOR": ("Toronto", "Maple Leafs"),
    "UTA": ("Utah", "Mammoth"), "VAN": ("Vancouver", "Canucks"), "VGK": ("Vegas", "Golden Knights"),
    "WPG": ("Winnipeg", "Jets"), "WSH": ("Washington", "Capitals"),
}
LOGO = "https://assets.nhle.com/logos/nhl/svg/{tri}_{variant}.svg"
ET = "America/New_York"
STATUS_WORD = {"Confirmed": "Confirmed", "Likely": "Likely", "Expected": "Expected", "Unconfirmed": "Unconfirmed",
               "manual": "Manual", "projected": "Projected"}

CSS = """
<style>
.gc{border:1px solid rgba(128,128,128,.28);border-radius:12px;padding:14px 18px 10px;margin:2px 0;
    font-size:14px;line-height:1.35;color:inherit}
.gc *{box-sizing:border-box}
.gc .top{display:flex;justify-content:space-between;font-size:12px;opacity:.75;gap:8px;flex-wrap:wrap}
.gc .top b{opacity:1;letter-spacing:.04em}
.gc .teams{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:10px;margin:8px 0 6px}
.gc .team{display:flex;align-items:center;gap:10px;min-width:0}
.gc .team.home{justify-content:flex-end;text-align:right}
.gc .team img{width:38px;height:38px;flex:none}
.gc .city{font-size:11px;letter-spacing:.06em;text-transform:uppercase;opacity:.65}
.gc .nick{font-size:22px;font-weight:700;line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.gc .goalie{font-size:12px;opacity:.75}
.gc .score{text-align:center}
.gc .score .n{font-size:34px;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.gc .score .n .lo{opacity:.55;font-weight:700}
.gc .score .dash{opacity:.35;margin:0 8px}
.gc .score .lbl{font-size:10px;letter-spacing:.12em;opacity:.6;font-weight:700}
.gc .bar{display:flex;align-items:center;gap:10px;margin:6px 0 10px;font-size:13px;font-variant-numeric:tabular-nums}
.gc .bar .track{position:relative;flex:1;height:10px;border-radius:6px;overflow:hidden;
    background:rgba(148,163,184,.35)}
.gc .bar .fill{position:absolute;top:0;bottom:0;background:rgba(59,130,246,.85)}
.gc .bar .mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:currentColor;opacity:.55}
.gc .row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:8px 0;
    border-top:1px solid rgba(128,128,128,.18);font-variant-numeric:tabular-nums}
.gc .row .k{font-size:11px;letter-spacing:.08em;font-weight:700;opacity:.7;width:86px}
.gc .side{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.gc .side.right{margin-left:auto}
.gc .t{font-weight:700}
.gc .m{font-size:11px;letter-spacing:.06em;opacity:.6}
.gc .v{font-weight:700;font-size:15px}
.gc .book{font-size:12px;opacity:.65}
.gc .ev{font-size:12px;opacity:.7}
.gc .badge{font-size:11px;font-weight:700;letter-spacing:.06em;padding:2px 8px;border-radius:999px;white-space:nowrap}
.gc .badge.pick{background:rgba(34,197,94,.18);color:rgb(22,163,74)}
.gc .badge.news{background:rgba(245,158,11,.18);color:rgb(217,119,6)}
.gc .badge.final{background:rgba(128,128,128,.18)}
.gc .badge.fav{background:rgba(234,179,8,.20);color:rgb(161,98,7)}
.gc .badge.val{background:rgba(16,185,129,.18);color:rgb(4,120,87)}
.gc .badge.fav_value{background:rgba(132,204,22,.24);color:rgb(63,98,18)}
.gc .badge.avoid{background:rgba(239,68,68,.14);color:rgb(185,28,28)}
.gc .foot{font-size:12px;opacity:.65;padding-top:8px;border-top:1px solid rgba(128,128,128,.18)}
@media (max-width:640px){.gc .nick{font-size:17px}.gc .score .n{font-size:24px}.gc .team img{width:28px;height:28px}
  .gc .row .k{width:auto}.gc .side.right{margin-left:0}}
</style>
"""

# Inside a bordered st.container the container draws the frame
EMBED_CSS = "<style>.gc{border:none;padding:2px 2px 0;margin:0}</style>"


def american(p: float) -> str:
    """Fair American price for probability p."""
    if p is None or not np.isfinite(p) or p <= 0 or p >= 1:
        return "–"
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"{100 * (1 - p) / p:+.0f}"


def fmt_price(v) -> str:
    return f"{int(v):+d}" if v is not None and pd.notna(v) else "–"


def _et(ts, fmt="%I:%M %p") -> str:
    try:
        return pd.Timestamp(ts).tz_convert(ET).strftime(fmt).lstrip("0")
    except Exception:
        return ""


def book_prices(r) -> Dict[str, List[Tuple[str, float]]]:
    """{'home'|'away'|'over'|'under': [(book, american price), ...]} for this game. DraftKings only for now;
    add other books here and the card shows the best one."""
    out = {}
    for side, col in (("home", "dk_home"), ("away", "dk_away"), ("over", "over_odds"), ("under", "under_odds")):
        v = r.get(col)
        if v is not None and pd.notna(v):
            out[side] = [("DraftKings", float(v))]
    return out


def best(prices: List[Tuple[str, float]]) -> Optional[Tuple[str, float]]:
    """Highest payout = best for the bettor (largest decimal price)."""
    if not prices:
        return None
    dec = lambda a: 1 + a / 100 if a > 0 else 1 + 100 / -a
    return max(prices, key=lambda bp: dec(bp[1]))


def projected_score(r) -> Tuple[float, float]:
    """(away, home) goals from the totals and goal-differential models."""
    total, diff = float(r["pred_total_goals"]), float(r.get("pred_goal_diff", 0.0) or 0.0)
    home = (total + diff) / 2
    return total - home, home


# Callout chips (tags from src/picks.tag). "news" isn't repeated here: the card already has ⚠ CHECK NEWS.
TAG_CHIP = {"fav_value": ("fav_value", "⭐💰 FAV + VALUE"), "favorite": ("fav", "⭐ FAVORITE"),
            "value": ("val", "💰 VALUE"), "avoid": ("avoid", "OVERPRICED")}


def tag_chip(cand: Optional[dict]) -> str:
    """Chip for a side's callout tag, with win % and model edge in the tooltip; '' when untagged."""
    if not cand or cand.get("tag") not in TAG_CHIP:
        return ""
    cls, text = TAG_CHIP[cand["tag"]]
    tip = (f'Win {100 * cand["p_blend"]:.1f}% (blend) · model edge {100 * cand["model_edge"]:+.1f}% vs the price'
           if "p_blend" in cand and "model_edge" in cand else "")
    return f'<span class="badge {cls}" title="{html.escape(tip)}">{text}</span>'


def card_html(r, picks: Dict[Tuple[int, str], dict], theme: str = "light", flag_gap: float = 0.08,
              result: str = "", watch_note: str = "") -> str:
    """One game card. picks: {(game_pk, pick label): candidate row} from src/picks.candidates."""
    e = html.escape
    away, home = r["away_team"], r["home_team"]
    ac, an = TEAMS.get(away, (away, away))
    hc, hn = TEAMS.get(home, (home, home))
    variant = "dark" if theme == "dark" else "light"
    p_home = r.get("pred_home_win_prob_blend")
    if p_home is None or pd.isna(p_home):
        p_home = float(r["pred_home_win_prob"])
    p_home = float(p_home)
    a_goals, h_goals = projected_score(r)
    hi_home = h_goals >= a_goals

    def goalie(side):
        name = r.get(f"goalie_name_{side}")
        src = STATUS_WORD.get(str(r.get(f"goalie_source_{side}") or ""), "")
        name = name if isinstance(name, str) and name else "TBD"
        other = r.get(f"goalie_other_name_{side}")
        clash = f" · ⚡ other source: {e(other)}" if isinstance(other, str) and other else ""
        return f"G {e(name)}{' · ' + src if src else ''}{clash}"

    def team(side, city, nick, tri):
        img = f'<img src="{LOGO.format(tri=e(tri), variant=variant)}" alt="{e(tri)}" loading="lazy">'
        text = (f'<div><div class="city">{e(city)}</div><div class="nick">{e(nick)}</div>'
                f'<div class="goalie">{goalie(side)}</div></div>')
        return f'<div class="team {side}">' + (img + text if side == "away" else text + img) + "</div>"

    # win bar: fill covers the home share from the right
    fill = f'<div class="fill" style="right:0;width:{100 * p_home:.1f}%"></div>'
    bar = (f'<div class="bar"><span><b>{e(away)}</b> {100 * (1 - p_home):.1f}%</span>'
           f'<div class="track">{fill}<div class="mid"></div></div>'
           f'<span>{100 * p_home:.1f}% <b>{e(home)}</b></span></div>')

    prices = book_prices(r)
    gap = r["pred_home_win_prob"] - r["market_home"] if pd.notna(r.get("market_home")) else np.nan

    def side_html(side, tri, p, align=""):
        b = best(prices.get(side, []))
        cand = picks.get((int(r["game_pk"]), f"{tri} ML"))
        badge = ""
        if cand is not None and cand["qualifies"]:
            badge = f'<span class="badge pick">◆ PICK · EV {100 * cand["ev"]:+.1f}%</span>'
        ev = f'<span class="ev">EV {100 * cand["ev"]:+.1f}%</span>' if cand is not None and not badge else ""
        price = (f'<span class="m">{"DK" if b and b[0] == "DraftKings" else "BEST"}</span> '
                 f'<span class="v">{fmt_price(b[1])}</span>' if b else '<span class="m">NO LINE</span>')
        return (f'<div class="side {align}"><span class="t">{e(tri)}</span><span class="m">FAIR</span>'
                f'<span class="v">{american(p)}</span>{price}{ev}{badge}{tag_chip(cand)}</div>')

    news = ""
    if np.isfinite(gap) and abs(gap) >= flag_gap:
        news = (f'<span class="badge news" title="Raw model {100 * abs(gap):.0f} pts from the market: usually '
                f'missing news (injury, goalie, lineup), not value">⚠ CHECK NEWS</span>')
    ml_row = (f'<div class="row"><span class="k">MONEYLINE</span>{side_html("away", away, 1 - p_home)}{news}'
              f'{side_html("home", home, p_home, "right")}</div>')

    tot = ""
    line = r.get("ou_line")
    if line is not None and pd.notna(line):
        parts = []
        for side, label in (("over", "Over"), ("under", "Under")):
            b = best(prices.get(side, []))
            cand = picks.get((int(r["game_pk"]), f"{label} {float(line):g}"))
            badge = (f' <span class="badge pick">◆ PICK · EV {100 * cand["ev"]:+.1f}%</span>'
                     if cand is not None and cand["qualifies"] else "")
            chip = tag_chip(cand)
            badge += f" {chip}" if chip else ""
            parts.append(f'<span>{label} {float(line):g} <span class="v">{fmt_price(b[1]) if b else "–"}</span>'
                         f'{" <span class=book>" + e(b[0]) + "</span>" if b else ""}{badge}</span>')
        lean = r.get("p_over_model")
        lean_txt = (f'<span class="ev">model P(over) {100 * lean:.0f}% vs market {100 * r["p_over_market"]:.0f}%</span>'
                    if lean is not None and pd.notna(lean) and pd.notna(r.get("p_over_market")) else "")
        tot = (f'<div class="row"><span class="k">TOTAL</span><span><span class="v">'
               f'{float(r["pred_total_goals"]):.2f}</span> projected</span>{"".join(parts)}{lean_txt}</div>')

    started = bool(r.get("final", False)) or str(r.get("res_status") or "") in ("LIVE", "CRIT", "FINAL", "OFF")
    right = (f'<span class="badge final">{e(result)}</span>' if result else
             f'Projected · line {_et(r.get("odds_updated_utc"))} ET' if pd.notna(r.get("odds_updated_utc")) else
             "Projected · no line")
    top = (f'<div class="top"><b>{e(_et(r["game_date"], "%a %I:%M %p").upper().replace(" 0", " "))} ET</b>'
           f'<span>{right}</span></div>')
    dim, plain = '<span class="lo">{:.2f}</span>', "{:.2f}"  # the lower projected score is dimmed
    a_txt = (dim if hi_home else plain).format(a_goals)
    h_txt = (plain if hi_home else dim).format(h_goals)
    score = (f'<div class="score"><div class="n">{a_txt}<span class="dash">–</span>{h_txt}</div>'
             f'<div class="lbl">PROJECTED SCORE</div></div>')
    teams = f'<div class="teams">{team("away", ac, an, away)}{score}{team("home", hc, hn, home)}</div>'

    stamps = []
    if pd.notna(r.get("odds_updated_utc")):
        stamps.append(f"line {_et(r['odds_updated_utc'])}")
    g_up = [r.get(f"goalie_updated_{s}") for s in ("away", "home")]
    g_up = [g for g in g_up if isinstance(g, str) and g]
    if g_up:
        stamps.append(f"goalies {_et(max(g_up))}")
    foot = (f'<div class="foot">Data as of: {" · ".join(stamps) + " ET" if stamps else "n/a"}'
            f'{" · " + e(watch_note) if watch_note else ""}{" · game under way" if started and not result else ""}'
            "</div>")
    return f'<div class="gc">{top}{teams}{bar}{ml_row}{tot}{foot}</div>'
