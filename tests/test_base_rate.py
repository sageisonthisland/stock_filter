"""CLAUDE.md §5.5 — base-rate integrity, for every control setting.

The share-weighted average of the four conditional crash rates must equal the
unconditional rate. This is the law of total probability, so a failure means the
conditional and unconditional figures were computed over different day sets —
exactly the bug that would make a conditional rate look impressive by comparing
it with the wrong base.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import kalman as K
from src import outcomes as O
from src import states as S

MEMORIES = list(C.control("trend_memory")["options"].values())
THRESHOLDS = list(C.control("vol_threshold_pct")["options"])
HORIZONS = list(C.control("horizon")["options"].values())
CRASHES = list(C.control("crash_threshold_pct")["options"])
SOURCES = list(C.VOL_SOURCE_COLUMNS)


def _table(daily, source, n_days, threshold, horizon, crash, with_ci=False):
    sig, pct, sbar = C.VOL_SOURCE_COLUMNS[source]
    kal = K.filter_drift(daily["ret"], daily[sig], daily[sbar], n_days)
    state = S.classify(kal.p_up, daily[pct], threshold, valid=~daily["is_burnin"])
    out = O.forward_outcomes(daily["close"], horizon, crash)
    return O.outcome_table(state, out, with_ci=with_ci)


@pytest.mark.parametrize(
    "n_days,threshold,horizon,crash",
    list(itertools.product(MEMORIES, THRESHOLDS, HORIZONS, CRASHES)),
)
def test_base_rate_identity_holds(daily, n_days, threshold, horizon, crash):
    table = _table(daily, "garch_wf", n_days, threshold, horizon, crash)
    weighted, base = O.base_rate_identity(table)
    assert weighted == pytest.approx(base, abs=1e-12), (
        f"N={n_days}, thr={threshold}, h={horizon}, crash={crash}: "
        f"weighted {weighted:.10f} vs unconditional {base:.10f}"
    )


@pytest.mark.parametrize("source", SOURCES)
def test_base_rate_identity_holds_for_every_volatility_source(daily, source, defaults):
    table = _table(
        daily, source, defaults["trend_memory_days"], defaults["vol_threshold_pct"],
        defaults["horizon_days"], defaults["crash_threshold_pct"],
    )
    weighted, base = O.base_rate_identity(table)
    assert weighted == pytest.approx(base, abs=1e-12)


@pytest.mark.parametrize(
    "n_days,threshold", list(itertools.product(MEMORIES, THRESHOLDS))
)
def test_shares_sum_to_one(daily, n_days, threshold, defaults):
    table = _table(
        daily, "garch_wf", n_days, threshold,
        defaults["horizon_days"], defaults["crash_threshold_pct"],
    )
    cond = table[table["state"] != O.BASE_ROW]
    assert cond["share"].sum() == pytest.approx(1.0, abs=1e-12)
    assert cond["n_days"].sum() == int(
        table.loc[table["state"] == O.BASE_ROW, "n_days"].iloc[0]
    )


def test_conditional_day_counts_partition_the_sample(daily, defaults):
    """No day may be counted in two states, or in none."""
    sig, pct, sbar = C.VOL_SOURCE_COLUMNS[defaults["vol_source"]]
    kal = K.filter_drift(daily["ret"], daily[sig], daily[sbar], defaults["trend_memory_days"])
    valid = ~daily["is_burnin"]
    state = S.classify(kal.p_up, daily[pct], defaults["vol_threshold_pct"], valid=valid)
    labelled = state.notna()
    # Every post-burn-in day with both inputs present must get exactly one label.
    inputs_present = kal.p_up.notna() & daily[pct].notna() & valid
    assert (labelled == inputs_present).all()
    assert state.value_counts().sum() == int(labelled.sum())


def test_crash_rates_are_probabilities(daily, defaults):
    table = _table(
        daily, "garch_wf", defaults["trend_memory_days"], defaults["vol_threshold_pct"],
        defaults["horizon_days"], defaults["crash_threshold_pct"], with_ci=True,
    )
    rates = table["crash_rate"].dropna()
    assert ((rates >= 0) & (rates <= 1)).all()
    ci = table.dropna(subset=["crash_rate_lo", "crash_rate_hi"])
    assert (ci["crash_rate_lo"] <= ci["crash_rate_hi"]).all()
    assert ((ci["crash_rate_lo"] >= 0) & (ci["crash_rate_hi"] <= 1)).all()


def test_deeper_crash_thresholds_give_lower_rates(daily, defaults):
    """Monotonicity: a 30% fall is a subset of the days that saw a 10% fall."""
    rates = []
    for crash in sorted(CRASHES):
        table = _table(
            daily, "garch_wf", defaults["trend_memory_days"],
            defaults["vol_threshold_pct"], defaults["horizon_days"], crash,
        )
        rates.append(float(table.loc[table["state"] == O.BASE_ROW, "crash_rate"].iloc[0]))
    assert rates == sorted(rates, reverse=True), rates


def test_longer_horizons_give_higher_rates(daily, defaults):
    """A 20% fall within 12 months includes every one within 6."""
    rates = []
    for horizon in sorted(HORIZONS):
        table = _table(
            daily, "garch_wf", defaults["trend_memory_days"],
            defaults["vol_threshold_pct"], horizon, defaults["crash_threshold_pct"],
        )
        rates.append(float(table.loc[table["state"] == O.BASE_ROW, "crash_rate"].iloc[0]))
    assert rates == sorted(rates), rates


def test_forward_windows_past_the_end_are_excluded_not_truncated(daily, defaults):
    h = defaults["horizon_days"]
    out = O.forward_outcomes(daily["close"], h, defaults["crash_threshold_pct"])
    assert out.fwd_log_ret.iloc[-h:].isna().all()
    assert out.fwd_mdd.iloc[-h:].isna().all()
    assert out.fwd_log_ret.iloc[: -h].notna().all()


def test_forward_outcomes_match_a_direct_computation(daily):
    """Guard the strided rolling-window trick against an off-by-one."""
    close = daily["close"].iloc[:600]
    h = 21
    out = O.forward_outcomes(close, h, 20)
    arr = close.to_numpy()
    for t in (0, 17, 300, len(arr) - h - 1):
        expected_ret = np.log(arr[t + h] / arr[t])
        expected_mdd = arr[t + 1 : t + h + 1].min() / arr[t] - 1.0
        assert out.fwd_log_ret.iloc[t] == pytest.approx(expected_ret, abs=1e-12)
        assert out.fwd_mdd.iloc[t] == pytest.approx(expected_mdd, abs=1e-12)


def test_episode_counts_never_exceed_crash_days(daily, defaults):
    table = _table(
        daily, "garch_wf", defaults["trend_memory_days"], defaults["vol_threshold_pct"],
        defaults["horizon_days"], defaults["crash_threshold_pct"],
    )
    assert (table["n_episodes"] <= table["n_crash_days"]).all()
    assert ((table["n_crash_days"] == 0) == (table["n_episodes"] == 0)).all()


def test_bootstrap_indices_have_the_right_shape_and_mean_block():
    rng = np.random.default_rng(0)
    n, mean_block = 5_000, 100
    idx = O.stationary_bootstrap_indices(n, mean_block, rng)
    assert idx.shape == (n,)
    assert idx.min() >= 0 and idx.max() < n
    # Count block starts: positions where the index is not the previous + 1.
    breaks = int((np.diff(idx) != 1).sum()) + 1
    observed_mean_block = n / breaks
    assert 0.5 * mean_block < observed_mean_block < 2.0 * mean_block, (
        f"mean block length came out at {observed_mean_block:.0f}, wanted ~{mean_block}"
    )
