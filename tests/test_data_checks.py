"""CLAUDE.md §3 — the data checks, as tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data as D


def test_gspc_passes_every_check(gspc):
    results = D.run_all_checks(gspc)
    failures = [str(r) for r in results if not r.ok]
    assert not failures, "\n".join(failures)


def test_gspc_covers_the_expected_span(gspc):
    assert gspc.index[0] <= pd.Timestamp("1928-01-05")
    assert gspc.index[-1] >= pd.Timestamp("2024-01-01")
    assert len(gspc) > 20_000


def test_extreme_days_are_the_ones_we_expect(gspc):
    """October 1987 must be flagged, and must be on the known-real list."""
    result = D.check_extreme_returns(gspc["close"])
    assert result.ok
    flagged = result.offenders
    assert "1987-10-19" in set(flagged.index.strftime("%Y-%m-%d"))
    assert flagged["known"].all()


def test_known_closures_are_flagged_but_not_failures(gspc):
    result = D.check_calendar_gaps(gspc.index)
    assert result.ok
    froms = set(result.offenders["from"].dt.strftime("%Y-%m-%d"))
    assert "1933-03-03" in froms, "the 1933 bank holiday should appear as a gap"


def test_duplicate_dates_are_detected():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-03"])
    frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)
    assert not D.check_no_duplicate_dates(frame).ok


def test_unsorted_dates_are_detected():
    idx = pd.to_datetime(["2020-01-03", "2020-01-02"])
    frame = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
    assert not D.check_monotone_dates(frame).ok


def test_an_invented_extreme_day_fails():
    """A 40% move on a date not on the known list must fail the check."""
    idx = pd.bdate_range("2015-01-01", periods=10)
    close = pd.Series(np.full(10, 100.0), index=idx)
    close.iloc[5] = 140.0
    assert not D.check_extreme_returns(close).ok


def test_log_returns_are_percent_scaled(gspc):
    ret = D.log_returns_pct(gspc["close"]).dropna()
    # Daily percent returns: standard deviation of order 1, not 0.01.
    assert 0.5 < ret.std() < 3.0
    assert ret.min() < -15.0  # 19 October 1987
    assert ret.abs().max() < 40.0


def test_cash_return_is_plausible(gspc):
    cash, source = D.cash_daily_return(gspc.index)
    assert isinstance(source, str) and source
    # Bill yields did print slightly negative in March 2020, so the floor is
    # not zero — but nothing beyond -1% annualised is a real quote.
    assert cash.min() * 252 > -0.01
    # A daily accrual above 20bps would mean a 50%+ annual yield.
    assert cash.max() < 0.002
    assert cash.loc["1928-01-03":"1933-12-31"].eq(0.0).all(), (
        "cash must earn nothing before the T-bill series begins"
    )


def test_recession_flag_is_binary_and_covers_known_recessions(gspc):
    flag, source = D.recession_flag(gspc.index)
    assert isinstance(source, str) and source
    assert set(np.unique(flag)) <= {0, 1}
    assert flag.loc["2008-10-01":"2008-12-31"].mean() == 1.0
    assert flag.loc["2020-03-02":"2020-04-30"].mean() == 1.0
    assert flag.loc["2017-01-01":"2017-12-31"].mean() == 0.0
    spans = D.recession_spans(flag)
    assert 10 <= len(spans) <= 25


def test_shiller_parses_if_cached():
    try:
        shiller = D.load_shiller()
    except FileNotFoundError:
        pytest.skip("Shiller workbook not cached")
    assert shiller.index[0] <= pd.Timestamp("1871-12-31")
    assert {"price", "cpi"} <= set(shiller.columns)
    assert shiller["price"].iloc[-1] > 1000
