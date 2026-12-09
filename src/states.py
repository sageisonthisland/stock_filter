"""The four states, and the continuous view behind them (CLAUDE.md §4.3).

Trend is up when P(beta_t > 0) >= 0.5, i.e. when the filtered drift is above
zero at all; volatility is turbulent when sigma_t's *trailing* percentile is at
or above the threshold control. Both inputs are causal, so the label for day t
is knowable at the close of day t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import STATE_ORDER

STATE_DTYPE = pd.CategoricalDtype(categories=STATE_ORDER, ordered=False)


def classify(
    p_up: pd.Series,
    vol_pct: pd.Series,
    vol_threshold_pct: float,
    valid: pd.Series | None = None,
) -> pd.Series:
    """Label each day with one of the four states.

    ``vol_threshold_pct`` is on a 0-100 scale (the control's units). Days whose
    inputs are missing — or which ``valid`` excludes, e.g. burn-in — come back
    as NaN rather than being silently bucketed.
    """
    thr = float(vol_threshold_pct) / 100.0
    up = p_up >= 0.5
    turbulent = vol_pct >= thr

    labels = pd.Series(pd.NA, index=p_up.index, dtype="object")
    ok = p_up.notna() & vol_pct.notna()
    if valid is not None:
        ok &= valid.reindex(p_up.index).fillna(False).astype(bool)

    labels[ok & ~turbulent & up] = "calm-up"
    labels[ok & turbulent & up] = "turbulent-up"
    labels[ok & ~turbulent & ~up] = "calm-down"
    labels[ok & turbulent & ~up] = "turbulent-down"
    return labels.astype(STATE_DTYPE).rename("state")


def state_shares(state: pd.Series) -> pd.Series:
    """Share of classified days in each state, in the canonical order."""
    counts = state.value_counts(dropna=True)
    counts = counts.reindex(STATE_ORDER).fillna(0).astype(int)
    total = counts.sum()
    return (counts / total if total else counts * np.nan).rename("share")


def trend_leg(p_up: pd.Series) -> pd.Series:
    return pd.Series(np.where(p_up >= 0.5, "up", "down"), index=p_up.index).where(
        p_up.notna()
    ).rename("trend")


def vol_leg(vol_pct: pd.Series, vol_threshold_pct: float) -> pd.Series:
    thr = float(vol_threshold_pct) / 100.0
    return pd.Series(
        np.where(vol_pct >= thr, "turbulent", "calm"), index=vol_pct.index
    ).where(vol_pct.notna()).rename("vol_regime")


def decile_bins(series: pd.Series, n_bins: int = 10) -> pd.Series:
    """Bin a 0-1 series into equal-width bins, labelled by bin index.

    Equal-width (not equal-count) on purpose: the vol percentile is already a
    uniform-by-construction quantity, and for P(beta>0) the interesting
    structure is in the tails near 0 and 1, which quantile bins would smear.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] += 1e-9
    idx = np.digitize(series.to_numpy(dtype="float64"), edges[1:-1], right=False)
    out = pd.Series(idx, index=series.index, dtype="float64")
    return out.where(series.notna()).rename(f"{series.name}_bin")


def continuous_grid(
    p_up: pd.Series,
    vol_pct: pd.Series,
    value: pd.Series,
    n_bins: int = 10,
    min_count: int = 20,
    agg: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``value`` over a (vol percentile x P(drift>0)) decile grid.

    Returns ``(grid, counts)``, both ``n_bins x n_bins``, with rows indexed by
    vol-percentile decile and columns by P(drift>0) decile. Cells with fewer
    than ``min_count`` days are NaN — the point of the continuous view is to
    show structure the hard thresholds hide, not to invent it from four days.
    """
    vb = decile_bins(vol_pct, n_bins)
    pb = decile_bins(p_up, n_bins)
    ok = vb.notna() & pb.notna() & value.notna()
    vi = vb[ok].to_numpy(dtype=int)
    pi = pb[ok].to_numpy(dtype=int)
    vals = value[ok].to_numpy(dtype="float64")

    grid = np.full((n_bins, n_bins), np.nan)
    counts = np.zeros((n_bins, n_bins), dtype=int)
    flat = vi * n_bins + pi
    counts_flat = np.bincount(flat, minlength=n_bins * n_bins)
    counts = counts_flat.reshape(n_bins, n_bins)
    if agg == "mean":
        sums = np.bincount(flat, weights=vals, minlength=n_bins * n_bins).reshape(
            n_bins, n_bins
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            grid = sums / counts
    elif agg == "median":
        order = np.argsort(flat, kind="stable")
        flat_s, vals_s = flat[order], vals[order]
        starts = np.searchsorted(flat_s, np.arange(n_bins * n_bins), side="left")
        ends = np.searchsorted(flat_s, np.arange(n_bins * n_bins), side="right")
        out = np.full(n_bins * n_bins, np.nan)
        for cell, (a, b) in enumerate(zip(starts, ends)):
            if b > a:
                out[cell] = np.median(vals_s[a:b])
        grid = out.reshape(n_bins, n_bins)
    else:
        raise ValueError(f"unknown agg {agg!r}")

    grid = np.where(counts >= min_count, grid, np.nan)
    return grid, counts
