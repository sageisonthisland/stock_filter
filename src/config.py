"""Paths and declared settings.

Everything that both the offline pipeline and the app need to agree on lives
here, so there is exactly one source of truth for defaults (CLAUDE.md §8).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CONFIG_DIR = ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"

# Files written by the offline pipeline and read by the app.
DAILY_PARQUET = DATA_PROCESSED / "daily.parquet"
GARCH_PARAMS_PARQUET = DATA_PROCESSED / "garch_params.parquet"
MARKOV_PARQUET = DATA_PROCESSED / "markov.parquet"
EPISODES_PARQUET = DATA_PROCESSED / "episodes.parquet"
SP500TR_PARQUET = DATA_PROCESSED / "sp500tr.parquet"
SHILLER_PARQUET = DATA_PROCESSED / "shiller.parquet"
STOCKS_PARQUET = DATA_PROCESSED / "stocks.parquet"
REFERENCE_PARQUET = DATA_PROCESSED / "reference_default.parquet"
MANIFEST_PATH = DATA_PROCESSED / "manifest.json"

TRADING_DAYS_PER_YEAR = 252


@functools.lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    """The declared settings from config/settings.yaml."""
    with open(SETTINGS_PATH) as fh:
        return yaml.safe_load(fh)


def control(name: str) -> dict[str, Any]:
    return settings()["controls"][name]


def default_controls() -> dict[str, Any]:
    """The §2 defaults, resolved to the values the computation functions take.

    Returned as the exact kwargs accepted by :func:`src.states.classify`,
    :func:`src.outcomes.outcome_table` and :func:`src.backtest.run_rule`, so
    "the default settings" means one thing everywhere (pipeline reference
    outputs, tests, and the app's initial render).
    """
    c = settings()["controls"]
    return {
        "trend_memory_label": c["trend_memory"]["default"],
        "trend_memory_days": c["trend_memory"]["options"][c["trend_memory"]["default"]],
        "vol_threshold_pct": c["vol_threshold_pct"]["default"],
        "horizon_label": c["horizon"]["default"],
        "horizon_days": c["horizon"]["options"][c["horizon"]["default"]],
        "crash_threshold_pct": c["crash_threshold_pct"]["default"],
        "vol_source": c["vol_source"]["options"][c["vol_source"]["default"]],
        "cost_bps": c["cost_bps"]["default"],
    }


def show_decisions_page() -> bool:
    """Panel 8 visibility.

    Precedence: environment variable (so a deployment can override without a
    code change) > config/settings.yaml. Streamlit secrets are consulted by the
    page itself, which is the only place `st` is importable.
    """
    env = os.environ.get("SHOW_DECISIONS_PAGE")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"}
    return bool(settings()["report"]["show_decisions_page"])


# Display names and colors for the four states. Fixed here so every chart and
# table in the app agrees.
STATE_ORDER = ["calm-up", "turbulent-up", "calm-down", "turbulent-down"]
# Validated as a categorical palette against the light chart surface:
# lightness band, chroma floor, adjacent-pair CVD separation (worst pair
# amber/green, protan dE 9.6), normal-vision floor (19.2) and >= 3:1 contrast
# all pass. State identity is additionally carried by text in every legend,
# table and hover label, so it is never colour alone.
STATE_COLORS = {
    "calm-up": "#1b7f4b",         # green: benign
    "turbulent-up": "#b58900",    # amber: rising but rough
    "calm-down": "#2d6ebd",       # blue: drifting down quietly
    "turbulent-down": "#a5342a",  # red: both signals adverse
}
STATE_LABELS = {
    "calm-up": "Calm · trend up",
    "turbulent-up": "Turbulent · trend up",
    "calm-down": "Calm · trend down",
    "turbulent-down": "Turbulent · trend down",
}

# Chart surface and ink. The app pins Streamlit's light theme, so the charts
# commit to a single light look rather than carrying two half-tuned ones.
SURFACE = "#ffffff"
SURFACE_ALT = "#f3f4f6"
INK = "#111827"
INK_MUTED = "#6b7280"
GRID = "#e5e7eb"

# Neutral series ink, for traces that carry no categorical identity.
SERIES_PRIMARY = "#111827"
SERIES_SECONDARY = "#6b7280"
RECESSION_FILL = "#d8d5d0"

# Sequential ramp (magnitude), single hue, lightness monotone.
SEQ_RED = ["#fbf0ee", "#f3d7d1", "#e7b3a9", "#d78b7e", "#c2604f", "#a5342a"]
SEQ_BLUE = ["#eef3fa", "#d2e0f2", "#a9c4e6", "#7aa3d6", "#4c81c6", "#2d6ebd"]
# Diverging ramp (polarity), two hues with a neutral grey midpoint.
DIVERGING = ["#a5342a", "#c2604f", "#d78b7e", "#e8e6e3", "#7aa3d6", "#4c81c6", "#2d6ebd"]

VOL_SOURCE_COLUMNS = {
    "garch_wf": ("sigma_garch_wf", "volpct_garch_wf", "sbar_garch_wf"),
    "garch_fs": ("sigma_garch_fs", "volpct_garch_fs", "sbar_garch_fs"),
    "ewma": ("sigma_ewma", "volpct_ewma", "sbar_ewma"),
}

VOL_SOURCE_CAVEAT = {
    "garch_wf": "Causal: parameters refit each year-end on data available then.",
    "garch_fs": "Mild look-ahead: one parameter set fitted on the whole history.",
    "ewma": "Causal: fixed decay, no fitted parameters.",
}

DISCLAIMER = (
    "Educational analysis of historical data, not investment advice. "
    "Nothing here forecasts the timing, size, or likelihood of any future "
    "market move."
)
