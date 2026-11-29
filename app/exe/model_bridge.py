"""Access to the prediction model package (packages/nhl_model/nhl_model/src) from any dashboard page.

The package is loaded under the private name `nhl_model_src` because the repo root also has a `src/`
directory. Everything here is optional: if the model files are missing (e.g. on a deploy without
outputs/), callers get None / empty frames and should simply hide their model sections.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PKG = os.path.join(ROOT, "packages", "nhl_model", "nhl_model")
CARD = os.path.join(PKG, "model_card.json")


def model_module(sub: str):
    name = "nhl_model_src"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(PKG, "src", "__init__.py"),
                                                      submodule_search_locations=[os.path.join(PKG, "src")])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module(f"{name}.{sub}")


def blend_weight() -> float:
    try:
        with open(CARD) as f:
            return float(json.load(f).get("blend_weight_model", 0.1))
    except Exception:
        return 0.1


@st.cache_data(ttl=600, show_spinner=False)
def pregame() -> pd.DataFrame:
    """Best pre-game prediction per game (live log first, then walk-forward backtest)."""
    try:
        return model_module("scorecard").load_pregame()
    except Exception:
        return pd.DataFrame()


def grade_results(results: pd.DataFrame):
    """-> (graded per-game frame, summary dict) for results with game_pk/home_score/away_score."""
    sc = model_module("scorecard")
    pre = pregame()
    if pre.empty or results.empty:
        return pd.DataFrame(), {"games": 0}
    g = sc.grade(pre, results, w=blend_weight())
    return g, sc.summarize(g)


@st.cache_data(show_spinner=False)
def zamboni_results_take(prose: str):
    """Zamboni rewords the code-written slate summary (scorecard.slate_prose(..., log_loss=False)) in its
    broadcast voice, behind the grounding checks. Cached per text. -> (text or None, status)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from dev.zamboni.picks_explainer import rewrite_results
    return rewrite_results(prose)
