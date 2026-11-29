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
    "ladies", "gentlemen", "folks", "fans", "hockey", "what", "talk", "buckle", "and", "but", "last", "night",
    "of", "on", "in", "with", "the", "a", "an", "it", "that", "this", "no",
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
        singular = re.sub(r"(?<=[a-z])s$", "", base)  # "Underdogs" when the facts say "underdog"
        if not ({base, singular} & _OK_WORDS) and base not in facts.lower() and singular not in facts.lower():
            bad.append(f"name {w}")
    if n_picks == 0 and re.search(r"\b(take|back|hammer|play|bet on|recommend(ed)?)\b\s+(the\s+)?[A-Z]{2,3}\b", text):
        bad.append("suggests a pick although none qualified")
    return bad


RESULTS_SYSTEM = (
    "You are Agent Zamboni, the analytics assistant for Rinklytics. You review how the pre-game model and the "
    "betting market did against tonight's NHL results. Rules: use ONLY the facts given; copy numbers exactly and "
    "never calculate new ones (no sums, differences or percentages of your own); "
    "only for the game they belong to; refer to teams by the three-letter codes used in the facts; a lower log "
    "loss is better; one night is a small sample, so describe what happened without judging the model (no words "
    "like poorly, well, struggled); no betting advice. Write 3-4 plain sentences, no lists, no headings."
)


def explain(facts: str, n_picks: int, post: Callable[[str, dict], Optional[str]] = _post) -> Tuple[Optional[str], str]:
    """Explain the top-picks screen. -> (explanation or None, status)."""
    return grounded(facts, SYSTEM, "Explain tonight's screen result.", n_picks=n_picks, post=post)


# One night is noise: a results review may describe what happened, never grade the model.
VERDICT = re.compile(r"\b(poor(ly)?|struggl\w*|excellent|terrible|impressive|well|badly|strong(ly)?|weak(ly)?|"
                     r"fared|outperform\w*|underperform\w*|failed|success\w*|mixed|accurate(ly)?|inaccurate\w*|"
                     r"correctly|incorrectly|predicted (the |an |several |many )?upsets?)\b", re.I)
_FAV = re.compile(r"favou?rites? \(blend\) won (\d+) of (\d+); underdogs won (\d+)", re.I)


def results_problems(text: str, facts: str) -> List[str]:
    """Rules a small model breaks while every number still appears in the facts: grading the model on one
    night, swapping the favourite/underdog counts, and talking about a market that had no line."""
    bad = []
    m = VERDICT.search(text)
    if m:
        bad.append(f"verdict '{m.group(0)}'")
    f = _FAV.search(facts)
    if f:
        fav, games, dogs = f.groups()
        for word, want in (("favou?rites?", fav), ("underdogs?", dogs)):
            for hit in re.finditer(rf"\b{word}\b\D{{0,40}}?(\d+)", text, re.I):
                if hit.group(1) not in (want, games):
                    bad.append(f"{hit.group(0)[:30]}… (should be {want})")
    if "log loss" not in facts.lower() and re.search(r"\bmarket\b", text, re.I):
        bad.append("mentions the market although no game had a line")
    return bad


REWRITE_SYSTEM = (
    "You are Agent Zamboni, the voice of Rinklytics. Rewrite the given summary of NHL results in a lively "
    "hockey-broadcast voice. Keep every fact and number exactly as written; add no new facts, numbers, teams or "
    "opinions about the model; refer to teams by the three-letter codes used; say 'on this slate', not 'tonight'; "
    "2-3 sentences, no lists."
)


def rewrite_results(prose: str, post: Callable[[str, dict], Optional[str]] = _post) -> Tuple[Optional[str], str]:
    """Reword a code-written, already-correct slate summary (scorecard.slate_prose) in Zamboni's voice.
    Small local models misstate facts when they summarize raw numbers, but can reword a correct text; the
    same grounding checks apply, with the summary split into one sentence per line as the evidence."""
    evidence = "\n".join(re.split(r"(?<=[.!?])\s+", prose.strip()))
    return grounded(evidence, REWRITE_SYSTEM, f"SUMMARY:\n{prose}\n\nRewrite it.", n_picks=0, post=post,
                    max_tokens=200, extra_check=results_problems)


def explain_results(facts: str, post: Callable[[str, dict], Optional[str]] = _post) -> Tuple[Optional[str], str]:
    """Review pre-game model vs results for a slate (scorecard.slate_facts). -> (explanation or None, status)."""
    has_market = "log loss" in facts.lower()
    task = ("Summarize how the pre-game model and market did on this slate." if has_market else
            "Summarize how the pre-game model did on this slate. There was no betting line, so do not mention "
            "the market.")
    return grounded(facts, RESULTS_SYSTEM, task, n_picks=0, post=post, max_tokens=240,  # 0: no bet suggestions
                    extra_check=results_problems)


def grounded(facts: str, system: str, task: str, n_picks: Optional[int] = None,
             post: Callable[[str, dict], Optional[str]] = _post, max_tokens: int = 260,
             extra_check: Optional[Callable[[str, str], List[str]]] = None) -> Tuple[Optional[str], str]:
    """Any short LLM explanation over deterministic facts, behind the grounding check.
    n_picks=0 also rejects replies that suggest a bet; extra_check adds task-specific rules."""
    base = os.environ.get("ZAMBONI_LLM_URL") or OLLAMA_URL
    url, alive, model = resolve_lm_studio_endpoint(base)
    if not alive and base.rstrip("/") != OLLAMA_URL:
        url, alive, model = resolve_lm_studio_endpoint(OLLAMA_URL)
    if not alive:
        return None, "local LLM not reachable (start Ollama, e.g. run_local.ps1)"
    payload = {"model": model, "temperature": 0.1, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": f"FACTS:\n{facts}\n\n{task}"}]}
    bad: List[str] = []
    for attempt in range(2):  # one retry, cooler, when the first reply fails the grounding check
        try:
            raw = post(url, {**payload, "temperature": 0.1 if attempt == 0 else 0.0})
        except Exception as exc:  # timeouts, connection resets
            return None, f"LLM request failed: {exc.__class__.__name__}"
        text = clean_zamboni_prose(raw or "").strip()
        if not text:
            return None, f"{model} returned nothing"
        bad = check(text, facts, n_picks if n_picks is not None else 1)
        if extra_check:
            bad += extra_check(text, facts)
        if not bad:
            return text, f"{model} · grounded on the facts"
    return None, f"{model} reply dropped by the grounding check ({', '.join(bad[:3])}); showing the facts instead"
