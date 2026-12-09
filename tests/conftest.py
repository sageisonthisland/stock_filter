"""Shared fixtures. Session-scoped so the real series is loaded once."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: expensive checks (walk-forward refits over long windows)"
    )


@pytest.fixture(scope="session")
def gspc() -> pd.DataFrame:
    try:
        return D.load_prices("gspc")
    except FileNotFoundError:
        pytest.skip("^GSPC not cached; run `make data`")


@pytest.fixture(scope="session")
def returns(gspc) -> pd.Series:
    return D.log_returns_pct(gspc["close"]).dropna()


@pytest.fixture(scope="session")
def daily() -> pd.DataFrame:
    if not C.DAILY_PARQUET.exists():
        pytest.skip("data/processed/daily.parquet missing; run `make model`")
    frame = pd.read_parquet(C.DAILY_PARQUET)
    for col in frame.columns:
        if col.startswith(("sigma_", "volpct_", "sbar_", "p_high_vol")):
            frame[col] = frame[col].astype("float64")
    return frame


@pytest.fixture(scope="session")
def reference() -> pd.DataFrame:
    if not C.REFERENCE_PARQUET.exists():
        pytest.skip("reference outputs missing; run `make model`")
    return pd.read_parquet(C.REFERENCE_PARQUET)


@pytest.fixture(scope="session")
def defaults() -> dict:
    return C.default_controls()
