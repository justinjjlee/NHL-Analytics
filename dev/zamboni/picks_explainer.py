"""Agent Zamboni explains the deterministic bet screen (packages/nhl_model/nhl_model/src/picks.py).

The LLM never chooses picks. It gets the screen's plain-text facts and writes a short explanation;
the reply is dropped (and the facts shown instead) if it cites a number or name that is not in the
facts, or if it names a pick when the screen found none. Works with any OpenAI-compatible server:
ZAMBONI_LLM_URL (default Ollama at http://127.0.0.1:11434/v1) and ZAMBONI_LLM_MODEL.
"""
from __future__ import annotations

import os
import re
from typing import Callable, List, Optional, Tuple

import requests

from .env_utils import resolve_lm_studio_endpoint
from .guardrails import clean_zamboni_prose
from .synthesizer import unsupported_names, unsupported_numbers

OLLAMA_URL = "http://127.0.0.1:11434/v1"
TIMEOUT = float(os.environ.get("ZAMBONI_LLM_TIMEOUT", "300"))
# Sentence starters and betting words a correct explanation may capitalize without them being in the facts.
_OK_WORDS = {
    "today", "tonight", "none", "no", "since", "because", "only", "all", "even", "without", "although", "so",
    "thus", "therefore", "instead", "until", "unless", "if", "once", "every", "each", "most", "nothing",
    "model", "market", "blend", "picks", "pick", "bets", "bet", "betting", "draftkings", "zamboni", "expected",
    "value", "moneyline", "total", "totals", "over", "under", "closest", "qualifying", "news", "goalie",
    "goalies", "starters", "backtest", "price", "prices", "margin", "vig", "edge", "fair", "raw", "check",
    "here", "right", "rather", "then", "than", "one", "two", "three", "four", "five", "first", "second",
}

SYSTEM = (
    "You are Agent Zamboni, the analytics assistant for Rinklytics. You explain the output of a fixed, "
    "rule-based bet screen for tonight's NHL slate. Rules: use ONLY the facts given; copy numbers exactly "
    "and only for the game they belong to; refer to teams by the three-letter codes used in the facts; "
    "never add, remove or re-rank picks; never call anything a lock or guarantee; if there are zero "
    "qualifying picks, say so plainly and explain why using the facts. Write 3-4 plain sentences, no lists, "
    "no headings."
)


def _post(url: str, payload: dict) -> Optional[str]:
    r = requests.post(f"{url}/chat/completions", json=payload, timeout=TIMEOUT)
    if r.status_code != 200:
        return None
    return r.json()["choices"][0]["message"]["content"]


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")
_GAME = re.compile(r"\b([A-Z]{2,3}) @ ([A-Z]{2,3})\b")


def _nums(s: str) -> set:
    return {float(n) for n in _NUM.findall(_DATE.sub(" ", s.replace(",", "")))}


def sentence_problems(text: str, facts: str) -> List[str]:
    """Every number in a sentence (single digits included) must appear in the fact lines about the teams
    that sentence names, or in the general lines (those naming no game). Catches a small model moving a
    figure from one game to another, e.g. '8 points off' for a game whose gap was 3."""
    lines = facts.splitlines()
    teams = {t for g in _GAME.findall(facts) for t in g}
    general = _nums("\n".join(l for l in lines if not _GAME.search(l)))
    bad = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        named = {t for t in teams if re.search(rf"\b{t}\b", sent)}
        allowed = set(general)
        for l in lines:
            if named and any(re.search(rf"\b{t}\b", l) for t in named):
                allowed |= _nums(l)
        bad += [f"{n:g} in '{sent[:40]}...'" for n in _nums(sent) if n not in allowed]
    return bad


def check(text: str, facts: str, n_picks: int) -> List[str]:
    """Problems that make the explanation unsafe to show (empty list = OK)."""
    bad = [f"number {n}" for n in unsupported_numbers(text, facts)]
    bad += [f"number {p}" for p in sentence_problems(text, facts)]
    for w in unsupported_names(text, facts):
        base = re.sub(r"['’]s$", "", w).lower()
        if base not in _OK_WORDS and base not in facts.lower():
            bad.append(f"name {w}")
    if n_picks == 0 and re.search(r"\b(take|back|hammer|play|bet on|recommend(ed)?)\b\s+(the\s+)?[A-Z]{2,3}\b", text):
        bad.append("suggests a pick although none qualified")
    return bad


def explain(facts: str, n_picks: int, post: Callable[[str, dict], Optional[str]] = _post) -> Tuple[Optional[str], str]:
    """-> (explanation or None, status). status says which model answered or why nothing is shown."""
    base = os.environ.get("ZAMBONI_LLM_URL") or OLLAMA_URL
    url, alive, model = resolve_lm_studio_endpoint(base)
    if not alive and base.rstrip("/") != OLLAMA_URL:
        url, alive, model = resolve_lm_studio_endpoint(OLLAMA_URL)
    if not alive:
        return None, "local LLM not reachable (start Ollama, e.g. run_local.ps1)"
    payload = {"model": model, "temperature": 0.1, "max_tokens": 260,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": f"FACTS:\n{facts}\n\nExplain tonight's screen result."}]}
    bad: List[str] = []
    for attempt in range(2):  # one retry, cooler, when the first reply fails the grounding check
        try:
            raw = post(url, {**payload, "temperature": 0.1 if attempt == 0 else 0.0})
        except Exception as exc:  # timeouts, connection resets
            return None, f"LLM request failed: {exc.__class__.__name__}"
        text = clean_zamboni_prose(raw or "").strip()
        if not text:
            return None, f"{model} returned nothing"
        bad = check(text, facts, n_picks)
        if not bad:
            return text, f"{model} · grounded on the screen's facts"
    return None, f"{model} reply dropped by the grounding check ({', '.join(bad[:3])}); showing the facts instead"
