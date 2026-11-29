"""Deterministic bet screen: which moneyline / total sides clear an expected-value bar at the real price.

The probability used is the market-anchored blend (logit blend of the de-vigged line and the model,
with the model weight fitted by scripts/backtest.py), never the raw model: the raw model's big
disagreements with the market have historically been mostly noise. A side qualifies only when

  * EV = p_blend * decimal_price - 1 >= min_ev (after the bookmaker's margin, which is in the price),
  * the raw model is not 8+ points away from the market (those gaps usually mean missing news),
  * both starting goalies are Confirmed (Daily Faceoff or ESPN) or entered manually,
  * the game has not started.

Most slates produce no qualifying side. That is the expected result for a model with no proven edge:
with a 10% model weight the blend moves the fair price by about a tenth of the model's disagreement,
which rarely covers the ~2-2.5% margin built into each side.

An LLM may *explain* the output of this module; it never chooses picks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import american_to_decimal

MIN_EV = 0.02
FLAG_GAP = 0.08
CONFIRMED = ("Confirmed", "manual")
COLUMNS = ["game_pk", "matchup", "market", "pick", "price", "decimal", "p_fair", "p_model", "p_blend",
           "edge_pts", "ev", "status", "qualifies"]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(p_market, p_model, w):
    """Logit-space blend; w = weight on the model (0 = market only)."""
    return 1 / (1 + np.exp(-((1 - w) * _logit(p_market) + w * _logit(p_model))))


def _num(r, k):
    v = r.get(k, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def candidates(slate: pd.DataFrame, w_ml: float, w_tot: float, min_ev: float = MIN_EV,
               flag_gap: float = FLAG_GAP) -> pd.DataFrame:
    """Every priced side on the slate (home/away moneyline, over/under), scored and screened.

    slate needs: game_pk, home_team, away_team, pred_home_win_prob, market_home, dk_home, dk_away and,
    for totals, ou_line, p_over_market, p_over_model, over_odds, under_odds. Optional: already_final,
    goalie_source_home/away.
    """
    out = []
    for _, r in slate.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        final = bool(r.get("already_final", False)) if pd.notna(r.get("already_final", False)) else False
        srcs = [str(r.get(f"goalie_source_{s}", "") or "") for s in ("home", "away")]
        has_src = any(f"goalie_source_{s}" in r for s in ("home", "away"))
        unconfirmed = has_src and any(s not in CONFIRMED for s in srcs)

        def add(market, pick, price, p_fair, p_model, w):
            dec = float(american_to_decimal(price))
            pb = float(blend(p_fair, p_model, w))
            ev = pb * dec - 1
            gap = p_model - p_fair
            if final:
                status = "game already final"
            elif abs(gap) >= flag_gap:
                status = f"model {100 * abs(gap):.0f} pts off the market: check news, not a bet"
            elif unconfirmed:
                status = "starting goalie not confirmed yet"
            elif ev < min_ev:
                status = f"EV {100 * ev:+.1f}% below the {100 * min_ev:.0f}% bar"
            else:
                status = "qualifies"
            out.append({"game_pk": r["game_pk"], "matchup": matchup, "market": market, "pick": pick,
                        "price": int(price), "decimal": dec, "p_fair": p_fair, "p_model": p_model, "p_blend": pb,
                        "edge_pts": 100 * (pb - p_fair), "ev": ev, "status": status,
                        "qualifies": status == "qualifies"})

        pm, ph = _num(r, "market_home"), _num(r, "pred_home_win_prob")
        dh, da = _num(r, "dk_home"), _num(r, "dk_away")
        if np.isfinite([pm, ph, dh, da]).all():
            add("Moneyline", f"{r['home_team']} ML", dh, pm, ph, w_ml)
            add("Moneyline", f"{r['away_team']} ML", da, 1 - pm, 1 - ph, w_ml)
        line, po_m, po = _num(r, "ou_line"), _num(r, "p_over_market"), _num(r, "p_over_model")
        oo, uo = _num(r, "over_odds"), _num(r, "under_odds")
        if np.isfinite([line, po_m, po, oo, uo]).all():
            add("Total", f"Over {line:g}", oo, po_m, po, w_tot)
            add("Total", f"Under {line:g}", uo, 1 - po_m, 1 - po, w_tot)
    return pd.DataFrame(out, columns=COLUMNS)


def top_picks(c: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Best qualifying side per game, highest EV first, at most n."""
    # .loc with an explicit bool mask: on an empty slate "qualifies" is object dtype, and c[mask] would
    # then be read as a column selection (returning a frame with no columns).
    q = c.loc[c["qualifies"].astype(bool)].sort_values("ev", ascending=False).drop_duplicates("game_pk")
    return q.head(n).reset_index(drop=True)


def closest(c: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Best side per game by EV regardless of qualification (to show why nothing cleared the bar)."""
    return c.sort_values("ev", ascending=False).drop_duplicates("game_pk").head(n).reset_index(drop=True)


def required_model_gap(w: float, min_ev: float = MIN_EV, price_dec: float = 1.91) -> float:
    """Raw model-vs-fair gap (prob pts, near 50%) needed for the blend to reach min_ev at a typical
    -110 price. Used to explain empty slates."""
    if w <= 0:
        return float("inf")
    p_need = (1 + min_ev) / price_dec
    p_fair = 1 / price_dec / (2 / price_dec)  # 0.5 after de-vig of a symmetric market
    # logit(p_need) = (1-w) logit(p_fair) + w logit(p_model)  ->  solve for p_model
    lm = (_logit(p_need) - (1 - w) * _logit(p_fair)) / w
    return float(1 / (1 + np.exp(-lm)) - p_fair)


def summary_facts(c: pd.DataFrame, picks: pd.DataFrame, w_ml: float, w_tot: float, min_ev: float = MIN_EV) -> str:
    """Plain-text evidence for the LLM explainer (and for the page when no LLM is available)."""
    lines = [f"Games screened: {c['game_pk'].nunique()}. Sides screened: {len(c)}. Qualifying picks: {len(picks)}.",
             f"Bar: expected value of at least {100 * min_ev:.0f}% at the DraftKings price, using the blend "
             f"(market with {100 * w_ml:.0f}% weight on the model for moneylines, {100 * w_tot:.0f}% for totals)."]
    if len(c):
        gap = required_model_gap(w_ml, min_ev)
        lines.append(f"At a -110 coin-flip price the raw model would need to beat the market by about "
                     f"{100 * gap:.0f} points for the moneyline blend to reach the bar. Very large gaps "
                     "are treated as missing news, not value.")
        kind = c["status"].str.replace(r"^EV .*", "EV below the bar", regex=True) \
            .str.replace(r"^model \d+ pts off.*", "model far off the market (check news)", regex=True)
        counts = kind.value_counts()
        lines.append("Why sides failed: " + "; ".join(f"{k} ({v})" for k, v in counts.items() if k != "qualifies"))
    for _, p in picks.iterrows():
        lines.append(f"PICK {p['matchup']}: {p['pick']} at {p['price']:+d}, blend {100 * p['p_blend']:.1f}% vs "
                     f"fair {100 * p['p_fair']:.1f}%, EV {100 * p['ev']:+.1f}%.")
    if picks.empty:
        for _, p in closest(c, 3).iterrows():
            lines.append(f"Closest: {p['matchup']} {p['pick']} at {p['price']:+d}, EV {100 * p['ev']:+.1f}% "
                         f"({p['status']}).")
    return "\n".join(lines)
