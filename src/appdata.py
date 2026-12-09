"""The app's data layer: cached loads and cached live computations.

The offline pipeline writes ``data/processed/``; this module reads those files
and recomputes the cheap, control-dependent parts — the Kalman drift filter,
state labels, forward-outcome tables, bootstrap intervals and the illustrative
backtest. Every function is wrapped in ``st.cache_data`` keyed on the control
values, and every one of them calls the same ``src/`` functions the pipeline
used, so there is one implementation of each computation.

Nothing here downloads data or fits a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from . import backtest as B
from . import config as C
from . import episodes as EP
from . import kalman as K
from . import markov as M
from . import outcomes as O
from . import states as S

# Columns stored as float32 to keep the committed Parquet small; promoted back
# to float64 before any recursion runs on them.
_PROMOTE_PREFIXES = ("sigma_", "volpct_", "sbar_", "p_high_vol")


@st.cache_data(show_spinner=False)
def load_daily() -> pd.DataFrame:
    frame = pd.read_parquet(C.DAILY_PARQUET)
    for col in frame.columns:
        if col.startswith(_PROMOTE_PREFIXES):
            frame[col] = frame[col].astype("float64")
    return frame


@st.cache_data(show_spinner=False)
def load_episodes() -> pd.DataFrame:
    return pd.read_parquet(C.EPISODES_PARQUET)


@st.cache_data(show_spinner=False)
def load_markov() -> pd.DataFrame:
    return pd.read_parquet(C.MARKOV_PARQUET)


@st.cache_data(show_spinner=False)
def load_garch_params() -> pd.DataFrame:
    return pd.read_parquet(C.GARCH_PARAMS_PARQUET)


@st.cache_data(show_spinner=False)
def load_manifest() -> dict:
    if not C.MANIFEST_PATH.exists():
        return {}
    return json.loads(C.MANIFEST_PATH.read_text())


@st.cache_data(show_spinner=False)
def load_side(name: str) -> pd.DataFrame | None:
    path = C.DATA_PROCESSED / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_reference_table() -> pd.DataFrame | None:
    path = C.DATA_PROCESSED / "reference_outcome_table.parquet"
    return pd.read_parquet(path) if path.exists() else None


def data_is_built() -> bool:
    return C.DAILY_PARQUET.exists() and C.MANIFEST_PATH.exists()


# --------------------------------------------------------------------------
# live computations
# --------------------------------------------------------------------------

@dataclass
class Core:
    """Everything the state map needs, for one (vol source, N, threshold)."""

    frame: pd.DataFrame      # close, sigma_ann, vol_pct, beta_ann, sd_ann, z, p_up, state
    burn_in_end: pd.Timestamp
    valid: pd.Series
    vol_source: str
    trend_memory_days: int
    vol_threshold_pct: float


@st.cache_data(show_spinner=False)
def compute_core(
    vol_source: str, trend_memory_days: int, vol_threshold_pct: float
) -> Core:
    """Kalman drift + state labels for one control combination."""
    daily = load_daily()
    sig_col, pct_col, sbar_col = C.VOL_SOURCE_COLUMNS[vol_source]

    kal = K.filter_drift(
        daily["ret"], daily[sig_col], daily[sbar_col], int(trend_memory_days)
    )
    valid = ~daily["is_burnin"]
    state = S.classify(kal.p_up, daily[pct_col], vol_threshold_pct, valid=valid)

    frame = pd.DataFrame(
        {
            "close": daily["close"],
            "ret": daily["ret"],
            "sigma": daily[sig_col],
            "sigma_ann": daily[sig_col] * np.sqrt(C.TRADING_DAYS_PER_YEAR),
            "vol_pct": daily[pct_col],
            "beta": kal.beta,
            "beta_ann": kal.beta_ann,
            "sd": kal.sd,
            "sd_ann": kal.sd_ann,
            "z": kal.z,
            "p_up": kal.p_up,
            "state": state,
            "cash_ret": daily["cash_ret"],
            "usrec": daily["usrec"],
            "is_burnin": daily["is_burnin"],
        }
    )
    for col in ("p_high_vol_fs", "p_high_vol_wf"):
        if col in daily:
            frame[col] = daily[col]

    burn_in_end = daily.index[daily["is_burnin"]].max()
    return Core(
        frame=frame, burn_in_end=burn_in_end, valid=valid, vol_source=vol_source,
        trend_memory_days=int(trend_memory_days), vol_threshold_pct=float(vol_threshold_pct),
    )


@st.cache_data(show_spinner=False)
def compute_outcome_table(
    vol_source: str,
    trend_memory_days: int,
    vol_threshold_pct: float,
    horizon_days: int,
    crash_threshold_pct: float,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Panel 5's table, including block-bootstrap intervals."""
    core = compute_core(vol_source, trend_memory_days, vol_threshold_pct)
    out = O.forward_outcomes(core.frame["close"], int(horizon_days), crash_threshold_pct)
    return O.outcome_table(core.frame["state"], out, with_ci=True, n_boot=n_boot)


@st.cache_data(show_spinner=False)
def compute_forward_outcomes(
    horizon_days: int, crash_threshold_pct: float
) -> pd.DataFrame:
    """Per-day forward outcomes (no control dependence beyond h and threshold)."""
    daily = load_daily()
    out = O.forward_outcomes(daily["close"], int(horizon_days), crash_threshold_pct)
    return out.frame()


@st.cache_data(show_spinner=False)
def compute_continuous_grid(
    vol_source: str,
    trend_memory_days: int,
    horizon_days: int,
    crash_threshold_pct: float,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """The decile-grid crash rate behind the four hard states (§4.3)."""
    core = compute_core(vol_source, trend_memory_days, 80.0)
    out = O.forward_outcomes(core.frame["close"], int(horizon_days), crash_threshold_pct)
    crash = out.crash.where(out.valid)
    return S.continuous_grid(
        core.frame["p_up"].where(core.valid),
        core.frame["vol_pct"].where(core.valid),
        crash.astype("float64"),
        n_bins=n_bins,
    )


@st.cache_data(show_spinner=False)
def compute_episodes(
    vol_source: str,
    trend_memory_days: int,
    vol_threshold_pct: float,
    min_depth: float = 0.10,
) -> pd.DataFrame:
    """Panel 6's table: episodes with the state at the peak and at -10%."""
    core = compute_core(vol_source, trend_memory_days, vol_threshold_pct)
    close = core.frame["close"]
    eps = EP.find_episodes(close, min_depth=min_depth)
    return EP.summarize_episodes(eps, close, state=core.frame["state"], level=0.10)


@dataclass
class Backtest:
    metrics: pd.DataFrame
    switches: pd.DataFrame
    strat_equity: pd.Series
    bh_equity: pd.Series
    strat_drawdown: pd.Series
    bh_drawdown: pd.Series
    weight: pd.Series
    settings: dict


@st.cache_data(show_spinner=False)
def compute_backtest(
    vol_source: str,
    trend_memory_days: int,
    vol_threshold_pct: float,
    cost_bps: float,
) -> Backtest:
    core = compute_core(vol_source, trend_memory_days, vol_threshold_pct)
    f = core.frame
    res = B.run_rule(
        f["close"], f["p_up"], f["vol_pct"], f["cash_ret"],
        vol_threshold_pct=vol_threshold_pct, cost_bps=cost_bps, valid=core.valid,
    )
    return Backtest(
        metrics=res.metrics, switches=res.switches,
        strat_equity=res.strat_equity, bh_equity=res.bh_equity,
        strat_drawdown=res.strat_drawdown, bh_drawdown=res.bh_drawdown,
        weight=res.weight, settings=res.settings,
    )


@st.cache_data(show_spinner=False)
def compute_robustness_grid(vol_source: str, cost_bps: float) -> pd.DataFrame:
    """The rule across the whole N x threshold grid (CLAUDE.md §8)."""
    daily = load_daily()
    sig_col, pct_col, sbar_col = C.VOL_SOURCE_COLUMNS[vol_source]
    return B.robustness_grid(
        daily["close"], daily["ret"], daily[sig_col], daily[sbar_col],
        daily[pct_col], daily["cash_ret"],
        memory_options=C.control("trend_memory")["options"],
        threshold_options=list(C.control("vol_threshold_pct")["options"]),
        cost_bps=cost_bps, valid=~daily["is_burnin"],
    )


@st.cache_data(show_spinner=False)
def compute_markov_agreement(
    vol_source: str, vol_threshold_pct: float, which: str = "p_high_vol_wf"
) -> pd.DataFrame | None:
    daily = load_daily()
    if which not in daily:
        return None
    _, pct_col, _ = C.VOL_SOURCE_COLUMNS[vol_source]
    valid = ~daily["is_burnin"]
    turbulent = (daily[pct_col] >= float(vol_threshold_pct) / 100.0).where(valid)
    return M.agreement_table(daily[which].where(valid), turbulent)


@st.cache_data(show_spinner=False)
def compute_total_return_comparison(
    vol_source: str, trend_memory_days: int, vol_threshold_pct: float, cost_bps: float
) -> pd.DataFrame | None:
    """The 1988+ cross-check on ^SP500TR: how much does omitting dividends matter?"""
    tr = load_side("sp500tr")
    if tr is None or tr.empty:
        return None
    core = compute_core(vol_source, trend_memory_days, vol_threshold_pct)
    f = core.frame
    start = tr.index[0]
    sub = f.loc[f.index >= start]
    if sub.empty:
        return None
    valid_sub = pd.Series(True, index=sub.index)

    rows = []
    for label, close in (("Price index (^GSPC)", sub["close"]),
                         ("Total return (^SP500TR)", tr["close"].reindex(sub.index).ffill())):
        res = B.run_rule(
            close, sub["p_up"], sub["vol_pct"], sub["cash_ret"],
            vol_threshold_pct=vol_threshold_pct, cost_bps=cost_bps, valid=valid_sub,
        )
        for series in ("Rule", "Buy and hold"):
            rows.append(
                {
                    "Index": label, "Series": series,
                    "CAGR %": res.metrics.loc[series, "CAGR %"],
                    "Max drawdown %": res.metrics.loc[series, "Max drawdown %"],
                }
            )
    out = pd.DataFrame(rows)
    # Kept as a string: Streamlit serialises DataFrame.attrs to JSON and a
    # Timestamp there would be silently dropped with a warning.
    out.attrs["start"] = start.strftime("%d %b %Y")
    return out
