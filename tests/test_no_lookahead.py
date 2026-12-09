"""CLAUDE.md §5.1 — no look-ahead.

The claim being tested: for any cut date T, every causal series recomputed on
data truncated at T is *identical* for days up to T to what the full-history run
produced. If that holds, nothing in the report could have used information from
after the day it describes.

The checks come in three layers:

1. Structural. Every walk-forward GARCH fit window must end strictly before the
   first day its parameters are applied to. This is a direct statement about the
   schedule and is cheap.
2. Pure filters. Truncation invariance for the trailing percentile, the trailing
   median, EWMA, the Kalman filter, the state labels and the backtest positions,
   driven by a sigma series taken as given. Cheap, exact, run on real data.
3. End-to-end, including the GARCH refits. Expensive (each cut date means
   re-estimating every annual fit), so it runs over a 25-year slice by default
   and over the full history only when `-m slow` is enabled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest as B
from src import config as C
from src import garch as G
from src import kalman as K
from src import states as S

CUT_DATES = ("1962-07-16", "1987-12-31", "2008-03-10", "2019-06-28")


# ---------------------------------------------------------------- structural

def test_walk_forward_fit_windows_end_before_they_are_applied(returns):
    """Layer 1: the refit schedule itself cannot see the future."""
    slice_ = returns.loc["1950-01-01":"1990-12-31"]
    wf = G.walk_forward_sigma(slice_, min_fit_years=5)

    schedule = wf.schedule
    for applied_year, fit_end in zip(schedule["applied_year"], schedule["fit_end"]):
        first_applied_day = pd.Timestamp(f"{int(applied_year) + 1}-01-01")
        if pd.Timestamp(fit_end) < wf.burn_in_end:
            # The first fit also covers burn-in, which §4.1 excludes wholesale.
            continue
        assert pd.Timestamp(fit_end) < first_applied_day, (
            f"fit ending {fit_end} is applied from {first_applied_day}"
        )


def test_burn_in_is_excluded_not_merely_marked(daily):
    """The one acknowledged look-ahead must be fenced off, not annotated."""
    assert daily["is_burnin"].any()
    assert not daily["is_burnin"].iloc[-1]
    # Burn-in is a prefix: no interior gaps.
    flipped = daily["is_burnin"].astype(int).diff().fillna(0)
    assert (flipped == 1).sum() == 0, "burn-in must be a leading block only"


# -------------------------------------------------------------- pure filters

@pytest.mark.parametrize("cut", CUT_DATES)
def test_trailing_statistics_are_truncation_invariant(daily, cut):
    sigma = daily["sigma_garch_wf"]
    full_pct = G.trailing_percentile(sigma)
    full_med = G.trailing_median(sigma)

    truncated = sigma.loc[:cut]
    cut_pct = G.trailing_percentile(truncated)
    cut_med = G.trailing_median(truncated)

    idx = cut_pct.dropna().index
    np.testing.assert_allclose(
        full_pct.reindex(idx).to_numpy(), cut_pct.reindex(idx).to_numpy(),
        rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        full_med.reindex(idx).to_numpy(), cut_med.reindex(idx).to_numpy(),
        rtol=0, atol=1e-12,
    )


@pytest.mark.parametrize("cut", CUT_DATES)
def test_ewma_is_truncation_invariant(returns, cut):
    full = G.ewma_sigma(returns)
    cut_s = G.ewma_sigma(returns.loc[:cut])
    idx = cut_s.index
    np.testing.assert_allclose(
        full.reindex(idx).to_numpy(), cut_s.to_numpy(), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("cut", CUT_DATES)
@pytest.mark.parametrize("n_days", [21, 126, 504])
def test_kalman_is_truncation_invariant(daily, cut, n_days):
    sigma, sbar = daily["sigma_garch_wf"], daily["sbar_garch_wf"]
    full = K.filter_drift(daily["ret"], sigma, sbar, n_days)
    sub = daily.loc[:cut]
    cut_res = K.filter_drift(sub["ret"], sigma.loc[:cut], sbar.loc[:cut], n_days)

    idx = cut_res.beta.index
    for name in ("beta", "sd", "z", "p_up", "q"):
        np.testing.assert_allclose(
            getattr(full, name).reindex(idx).to_numpy(),
            getattr(cut_res, name).to_numpy(),
            rtol=0, atol=1e-12, err_msg=f"{name} changed when data was truncated",
        )


@pytest.mark.parametrize("cut", CUT_DATES)
def test_states_and_backtest_positions_are_truncation_invariant(daily, cut, defaults):
    sigma, sbar = daily["sigma_garch_wf"], daily["sbar_garch_wf"]
    pct = daily["volpct_garch_wf"]
    thr = defaults["vol_threshold_pct"]
    n = defaults["trend_memory_days"]
    valid = ~daily["is_burnin"]

    full_kal = K.filter_drift(daily["ret"], sigma, sbar, n)
    full_state = S.classify(full_kal.p_up, pct, thr, valid=valid)
    full_bt = B.run_rule(daily["close"], full_kal.p_up, pct, daily["cash_ret"],
                         thr, defaults["cost_bps"], valid=valid)

    sub = daily.loc[:cut]
    cut_kal = K.filter_drift(sub["ret"], sigma.loc[:cut], sbar.loc[:cut], n)
    cut_state = S.classify(cut_kal.p_up, pct.loc[:cut], thr, valid=valid.loc[:cut])
    cut_bt = B.run_rule(sub["close"], cut_kal.p_up, pct.loc[:cut], sub["cash_ret"],
                        thr, defaults["cost_bps"], valid=valid.loc[:cut])

    idx = cut_state.index
    pd.testing.assert_series_equal(
        full_state.reindex(idx), cut_state, check_names=False
    )
    w_idx = cut_bt.weight.index
    np.testing.assert_array_equal(
        full_bt.weight.reindex(w_idx).to_numpy(), cut_bt.weight.to_numpy()
    )


def test_smoothed_drift_is_not_truncation_invariant(daily):
    """The negative control.

    If the smoothed (hindsight) series passed the same test, the test could not
    tell causal from non-causal and would be worthless. It must fail.
    """
    sigma, sbar = daily["sigma_garch_wf"], daily["sbar_garch_wf"]
    n = 126
    full = K.filter_drift(daily["ret"], sigma, sbar, n)
    full_sm = K.smooth_drift(full, sigma, n)

    cut = "1987-12-31"
    sub = daily.loc[:cut]
    cut_res = K.filter_drift(sub["ret"], sigma.loc[:cut], sbar.loc[:cut], n)
    cut_sm = K.smooth_drift(cut_res, sigma.loc[:cut], n)

    idx = cut_sm.index
    assert not np.allclose(
        full_sm.reindex(idx).to_numpy(), cut_sm.to_numpy(), atol=1e-10
    ), "the smoothed series should depend on future data — the test is miscalibrated"


# -------------------------------------------------------------- end-to-end

def _end_to_end_invariance(returns: pd.Series, cut: str, n_days: int = 126) -> None:
    full_wf = G.walk_forward_sigma(returns, min_fit_years=5)
    full_pct = G.trailing_percentile(full_wf.sigma)
    full_sbar = G.trailing_median(full_wf.sigma)
    full_kal = K.filter_drift(returns, full_wf.sigma, full_sbar, n_days)

    truncated = returns.loc[:cut]
    cut_wf = G.walk_forward_sigma(truncated, min_fit_years=5)
    cut_pct = G.trailing_percentile(cut_wf.sigma)
    cut_sbar = G.trailing_median(cut_wf.sigma)
    cut_kal = K.filter_drift(truncated, cut_wf.sigma, cut_sbar, n_days)

    # Compare only after burn-in, which §4.1 excludes from every statistic.
    idx = cut_wf.sigma.loc[cut_wf.burn_in_end:].dropna().index
    assert len(idx) > 1000, "not enough post-burn-in days to make the test meaningful"

    np.testing.assert_allclose(
        full_wf.sigma.reindex(idx).to_numpy(), cut_wf.sigma.reindex(idx).to_numpy(),
        rtol=0, atol=1e-10, err_msg="walk-forward sigma changed",
    )
    np.testing.assert_allclose(
        full_pct.reindex(idx).to_numpy(), cut_pct.reindex(idx).to_numpy(),
        rtol=0, atol=1e-10, err_msg="trailing percentile changed",
    )
    np.testing.assert_allclose(
        full_kal.p_up.reindex(idx).to_numpy(), cut_kal.p_up.reindex(idx).to_numpy(),
        rtol=0, atol=1e-10, err_msg="P(drift>0) changed",
    )


@pytest.mark.parametrize("cut", ["1985-06-28", "1995-12-29"])
def test_end_to_end_invariance_on_a_slice(returns, cut):
    """Layer 3, affordable version: 1965-2000, so each run is ~35 annual refits."""
    _end_to_end_invariance(returns.loc["1965-01-01":"2000-12-29"], cut)


@pytest.mark.slow
@pytest.mark.parametrize("cut", CUT_DATES)
def test_end_to_end_invariance_on_full_history(returns, cut):
    _end_to_end_invariance(returns, cut)
