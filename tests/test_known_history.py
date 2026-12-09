"""CLAUDE.md §5.4 — the model must agree with things we already know.

These are not statistical tests; they are the sanity checks that catch a sign
error, a shifted index, or a units mistake, because they encode facts about
market history that any correct implementation has to reproduce.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import episodes as EP

SQRT252 = np.sqrt(252.0)

# Episodes every correct run must find, with close-to-close depth bounds.
MAJOR = [
    ("1929 crash and slump", "1929-07-01", "1932-12-31", -0.95, -0.75),
    ("1973-74 bear market", "1973-01-01", "1974-12-31", -0.55, -0.40),
    ("dot-com unwind", "2000-01-01", "2002-12-31", -0.55, -0.42),
    ("global financial crisis", "2007-06-01", "2009-06-30", -0.62, -0.50),
    ("covid crash", "2020-01-01", "2020-06-30", -0.40, -0.28),
]

VOL_SPIKES = [
    ("Black Monday", "1987-10-15", "1987-11-15", 60.0),
    ("Lehman autumn", "2008-09-15", "2008-12-15", 50.0),
    ("covid crash", "2020-03-01", "2020-04-15", 50.0),
]


@pytest.mark.parametrize("label,start,end,floor", [(l, s, e, f) for l, s, e, f in VOL_SPIKES])
@pytest.mark.parametrize("col", ["sigma_garch_wf", "sigma_garch_fs", "sigma_ewma"])
def test_volatility_spikes_when_it_should(daily, label, start, end, floor, col):
    sigma_ann = daily.loc[start:end, col] * SQRT252
    assert sigma_ann.max() > floor, (
        f"{col}: {label} peaked at only {sigma_ann.max():.0f}% annualised"
    )


@pytest.mark.parametrize("label,start,end,floor", [(l, s, e, f) for l, s, e, f in VOL_SPIKES])
def test_volatility_percentile_is_extreme_in_those_windows(daily, label, start, end, floor):
    pct = daily.loc[start:end, "volpct_garch_wf"]
    assert pct.max() > 0.98, f"{label}: trailing percentile only reached {pct.max():.3f}"


def test_typical_volatility_is_plausible(daily):
    """A century of S&P daily data sits near 13-16% annualised at the median."""
    median = (daily["sigma_garch_wf"] * SQRT252).median()
    assert 10.0 < median < 20.0, f"median annualised sigma is {median:.1f}%"


@pytest.mark.parametrize("label,start,end,lo,hi", MAJOR)
def test_major_drawdowns_are_found_with_plausible_depths(daily, label, start, end, lo, hi):
    eps = EP.find_episodes(daily["close"], min_depth=0.20)
    window = eps[
        (eps["trough_date"] >= pd.Timestamp(start))
        & (eps["trough_date"] <= pd.Timestamp(end))
    ]
    assert len(window), f"{label}: no >=20% episode troughed in {start}..{end}"
    depth = float(window["depth"].min())
    assert lo <= depth <= hi, f"{label}: depth {depth:.3f} outside [{lo}, {hi}]"


def test_the_number_of_major_drawdowns_is_in_the_expected_range(daily):
    eps = EP.find_episodes(daily["close"], min_depth=0.20)
    assert 8 <= len(eps) <= 20, f"found {len(eps)} drawdowns of 20%+ since 1928"


def test_1929_is_the_deepest_and_slowest_to_recover(daily):
    eps = EP.find_episodes(daily["close"], min_depth=0.20)
    deepest = eps.loc[eps["depth"].idxmin()]
    assert deepest["peak_date"].year == 1929
    assert deepest["days_to_recover"] > 3_000  # over a decade of trading days


def test_episodes_are_internally_consistent(daily):
    eps = EP.find_episodes(daily["close"], min_depth=0.10)
    assert (eps["trough_date"] > eps["peak_date"]).all()
    assert (eps["trough"] < eps["peak"]).all()
    assert (eps["days_to_trough"] > 0).all()
    recovered = eps[eps["recovered"]]
    assert (recovered["recovery_date"] > recovered["trough_date"]).all()
    # Episodes must not overlap: each peak comes after the previous recovery.
    ordered = eps.sort_values("peak_date")
    prev_trough = ordered["trough_date"].shift(1)
    assert (ordered["peak_date"].iloc[1:] > prev_trough.iloc[1:]).all()


def test_drawdown_series_matches_the_episodes(daily):
    dd = EP.drawdown_series(daily["close"])
    assert dd.max() <= 1e-12
    eps = EP.find_episodes(daily["close"], min_depth=0.20)
    # The all-time worst drawdown must equal the deepest episode's depth.
    assert dd.min() == pytest.approx(float(eps["depth"].min()), abs=1e-9)


@pytest.mark.parametrize("col", ["p_high_vol_fs", "p_high_vol_wf"])
def test_markov_regime_is_turbulent_in_late_2008(daily, col):
    if col not in daily:
        pytest.skip(f"{col} not in the processed data")
    window = daily.loc["2008-09-15":"2008-12-31", col].dropna()
    assert len(window) > 30
    assert window.max() > 0.90, f"{col} peaked at only {window.max():.2f} in late 2008"
    assert window.mean() > 0.50, f"{col} averaged {window.mean():.2f} in late 2008"


@pytest.mark.parametrize("col", ["p_high_vol_fs", "p_high_vol_wf"])
def test_markov_regime_is_calm_in_the_mid_1990s(daily, col):
    """The negative half: a quiet stretch must not read as turbulent."""
    if col not in daily:
        pytest.skip(f"{col} not in the processed data")
    window = daily.loc["1993-01-01":"1995-12-31", col].dropna()
    assert len(window) > 300
    assert window.mean() < 0.35, f"{col} averaged {window.mean():.2f} in 1993-95"


def test_markov_turbulent_share_is_a_minority(daily):
    """A regime that fires most of the time would be describing nothing."""
    for col in ("p_high_vol_fs", "p_high_vol_wf"):
        if col not in daily:
            continue
        share = (daily[col].dropna() > 0.5).mean()
        assert 0.05 < share < 0.40, f"{col}: turbulent on {share:.0%} of days"


def test_the_1987_crash_did_not_flip_the_trend_leg(daily, reference):
    """A documented property of a causal filter, pinned so it cannot drift.

    The day after Black Monday the six-month drift filter still read well above
    0.5, because one day cannot outweigh six months. This is the concrete
    illustration of lag used on the Explorer and Findings pages; if the number
    moves, the prose has to move with it.
    """
    p_up = reference["p_up"]
    assert p_up.loc["1987-10-19"] > 0.60
    assert p_up.loc["1987-10-20"] > 0.60
    # And it was clearly turbulent by then.
    assert daily.loc["1987-10-20", "volpct_garch_wf"] > 0.95


def test_recent_history_is_present(daily):
    assert daily.index[-1] > pd.Timestamp("2024-01-01")
    assert daily["close"].iloc[-1] > 3_000
