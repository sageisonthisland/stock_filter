"""Cross-check: a 2-state Markov switching model on weekly returns (§4.4).

A completely different way of asking "is the market turbulent now?" — Hamilton's
regime-switching model with a switching mean and a switching variance, fitted
to weekly log returns. If it broadly agrees with the GARCH-percentile
classification, the state map is not an artefact of one volatility model.

The full-sample fit uses the whole history at every date, so it is descriptive
only and never feeds a state label or a forward-outcome table. A walk-forward
version (refit each year-end, filtered forward with fixed parameters) is also
computed, and that one is causal.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


def weekly_log_returns(close: pd.Series, freq: str = "W-FRI") -> pd.Series:
    """Weekly log returns in percent, from the last close of each week."""
    wk = close.dropna().resample(freq).last().dropna()
    return (100.0 * np.log(wk / wk.shift(1))).dropna().rename("ret_w")


@dataclass
class MarkovFit:
    p_high_vol: pd.Series          # filtered P(high-variance regime)
    params: pd.Series              # fitted parameters, as returned
    high_state: int                # which regime index is the high-variance one
    converged: bool
    n_obs: int
    kind: str                      # "full-sample" or "walk-forward"
    fit_log: pd.DataFrame | None = None


def _build(returns: pd.Series):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    return MarkovRegression(
        returns.to_numpy(dtype="float64"),
        k_regimes=2,
        trend="c",
        switching_variance=True,
    )


def _high_variance_state(params: pd.Series) -> int:
    """Index of the regime with the larger fitted variance."""
    sigmas = [float(params[f"sigma2[{k}]"]) for k in (0, 1)]
    return int(np.argmax(sigmas))


def fit_full_sample(returns: pd.Series) -> MarkovFit:
    """One fit on the whole weekly history — descriptive, uses future data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _build(returns).fit(disp=False, search_reps=12)
    params = pd.Series(res.params, index=res.model.param_names)
    high = _high_variance_state(params)
    probs = np.asarray(res.filtered_marginal_probabilities)[:, high]
    return MarkovFit(
        p_high_vol=pd.Series(probs, index=returns.index, name="p_high_vol_fs"),
        params=params,
        high_state=high,
        converged=bool(res.mle_retvals.get("converged", True)),
        n_obs=len(returns),
        kind="full-sample",
    )


def fit_walk_forward(
    returns: pd.Series, min_years: int = 15, progress: bool = False
) -> MarkovFit:
    """Refit each year-end on an expanding window; filter the next year forward.

    For year Y+1 the parameters estimated on weekly data through 31 Dec of year
    Y are held fixed and the Hamilton filter is run on the series up to the end
    of Y+1; only the probabilities for weeks inside Y+1 are kept. Those are
    causal: the filter at week w uses data up to w only, with parameters fixed
    before the year began.
    """
    years = returns.index.year.to_numpy()
    uniq = np.unique(years)
    needed_end = returns.index[0] + pd.DateOffset(years=min_years)
    eligible = [int(y) for y in uniq if returns.index[years == y][-1] >= needed_end]
    if not eligible:
        raise ValueError("not enough weekly history for a walk-forward Markov fit")
    first_fit_year = eligible[0]

    out = pd.Series(np.nan, index=returns.index, name="p_high_vol_wf")
    log_rows: list[dict] = []
    last_params: pd.Series | None = None
    last_high = 1

    for y in range(first_fit_year, int(uniq[-1]) + 1):
        window = returns[years <= y]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = _build(window).fit(disp=False, search_reps=8)
            params = pd.Series(res.params, index=res.model.param_names)
            high = _high_variance_state(params)
            converged = bool(res.mle_retvals.get("converged", True))
        except Exception as exc:  # keep the previous year's parameters
            if last_params is None:
                raise
            params, high, converged = last_params, last_high, False
            log_rows.append({"fit_year": y, "n_obs": len(window),
                             "converged": False, "note": str(exc)[:120]})
        else:
            log_rows.append({"fit_year": y, "n_obs": len(window),
                             "converged": converged, "note": ""})
        last_params, last_high = params, high
        if progress:
            print(f"    Markov fit through {y}: {len(window):,} weeks", flush=True)

        # Apply to the following year, filtering with these fixed parameters.
        target = y + 1
        if target > int(uniq[-1]):
            break
        applied = returns[years <= target]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filt = _build(applied).filter(params.to_numpy())
        probs = np.asarray(filt.filtered_marginal_probabilities)[:, high]
        mask = applied.index.year == target
        out.loc[applied.index[mask]] = probs[mask]

    return MarkovFit(
        p_high_vol=out,
        params=last_params if last_params is not None else pd.Series(dtype="float64"),
        high_state=last_high,
        converged=True,
        n_obs=len(returns),
        kind="walk-forward",
        fit_log=pd.DataFrame(log_rows),
    )


def to_daily(p_weekly: pd.Series, daily_index: pd.DatetimeIndex) -> pd.Series:
    """Step a weekly probability onto a daily index without look-ahead.

    A week's filtered probability is only known at that week's close, so it is
    carried forward from the following trading day.
    """
    shifted = p_weekly.copy()
    out = shifted.reindex(daily_index.union(shifted.index)).ffill().reindex(daily_index)
    return out.rename(p_weekly.name)


def agreement_table(
    p_high_vol: pd.Series, turbulent: pd.Series, threshold: float = 0.5
) -> pd.DataFrame:
    """Confusion table: Markov high-vol regime vs the vol-percentile label (§4.4)."""
    markov = (p_high_vol >= threshold)
    ok = p_high_vol.notna() & turbulent.notna()
    m = markov[ok]
    t = turbulent[ok].astype(bool)
    table = pd.DataFrame(
        [
            [int((~m & ~t).sum()), int((~m & t).sum())],
            [int((m & ~t).sum()), int((m & t).sum())],
        ],
        index=pd.Index(["Markov: calm regime", "Markov: turbulent regime"], name=""),
        columns=pd.Index(["percentile: calm", "percentile: turbulent"], name=""),
    )
    total = int(table.to_numpy().sum())
    table.attrs["agreement"] = (
        (int(table.iloc[0, 0]) + int(table.iloc[1, 1])) / total if total else np.nan
    )
    table.attrs["n"] = total
    return table
