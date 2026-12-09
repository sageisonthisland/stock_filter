"""CLAUDE.md §5.3 — the app reproduces the pipeline's reference outputs.

Both import the same functions from ``src``, so this mainly catches wiring and
caching bugs: a column read from the wrong place, a float32 round-trip, a
control default that drifted apart between the two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import kalman as K
from src import outcomes as O
from src import states as S


@pytest.fixture(scope="module")
def recomputed(daily, defaults):
    sig, pct, sbar = C.VOL_SOURCE_COLUMNS[defaults["vol_source"]]
    kal = K.filter_drift(
        daily["ret"], daily[sig], daily[sbar], defaults["trend_memory_days"]
    )
    valid = ~daily["is_burnin"]
    state = S.classify(kal.p_up, daily[pct], defaults["vol_threshold_pct"], valid=valid)
    out = O.forward_outcomes(
        daily["close"], defaults["horizon_days"], defaults["crash_threshold_pct"]
    )
    return kal, state, out


def test_kalman_matches_the_reference(reference, recomputed):
    kal, _, _ = recomputed
    for name in ("beta", "beta_ann", "sd", "z", "p_up", "q"):
        expected = reference[name].to_numpy()
        actual = (
            getattr(kal, name).to_numpy() if name != "beta_ann"
            else kal.beta_ann.to_numpy()
        )
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=1e-10,
            err_msg=f"{name} differs from the pipeline's reference output",
        )


def test_states_match_the_reference(reference, recomputed):
    _, state, _ = recomputed
    expected = reference["state"]
    actual = state.astype("object")
    # Compare with NaN treated as equal to NaN.
    same = (actual == expected) | (actual.isna() & expected.isna())
    assert same.all(), f"{int((~same).sum())} days differ"


def test_forward_outcomes_match_the_reference(reference, recomputed):
    _, _, out = recomputed
    np.testing.assert_allclose(
        out.fwd_log_ret.to_numpy(), reference["fwd_log_ret"].to_numpy(),
        rtol=0, atol=1e-12, equal_nan=True,
    )
    np.testing.assert_allclose(
        out.fwd_mdd.to_numpy(), reference["fwd_mdd"].to_numpy(),
        rtol=0, atol=1e-12, equal_nan=True,
    )
    np.testing.assert_array_equal(
        out.episode_of_trough.to_numpy(), reference["episode_of_trough"].to_numpy()
    )


def test_outcome_table_matches_the_reference(recomputed):
    path = C.DATA_PROCESSED / "reference_outcome_table.parquet"
    if not path.exists():
        pytest.skip("reference outcome table missing; run `make model`")
    expected = pd.read_parquet(path)
    _, state, out = recomputed
    actual = O.outcome_table(state, out)

    pd.testing.assert_series_equal(actual["state"], expected["state"])
    for col in ("n_days", "n_crash_days", "n_episodes"):
        pd.testing.assert_series_equal(
            actual[col], expected[col], check_dtype=False, check_names=False
        )
    for col in ("share", "crash_rate", "ret_median_pct", "dd_p90_pct",
                "crash_rate_lo", "crash_rate_hi"):
        np.testing.assert_allclose(
            actual[col].to_numpy(), expected[col].to_numpy(), rtol=1e-9, atol=1e-12,
            err_msg=f"{col} differs — is the bootstrap seed still fixed?",
        )


def test_bootstrap_is_deterministic(recomputed):
    """A seeded bootstrap must give the same interval twice."""
    _, state, out = recomputed
    a = O.outcome_table(state, out, n_boot=200)
    b = O.outcome_table(state, out, n_boot=200)
    np.testing.assert_array_equal(
        a["crash_rate_lo"].to_numpy(), b["crash_rate_lo"].to_numpy()
    )


def test_app_layer_agrees_with_direct_calls(daily, defaults, monkeypatch):
    """The cached app functions must return what the plain functions return."""
    from src import appdata as A

    core = A.compute_core.__wrapped__(
        defaults["vol_source"], defaults["trend_memory_days"],
        defaults["vol_threshold_pct"],
    )
    sig, pct, sbar = C.VOL_SOURCE_COLUMNS[defaults["vol_source"]]
    kal = K.filter_drift(
        daily["ret"], daily[sig], daily[sbar], defaults["trend_memory_days"]
    )
    np.testing.assert_allclose(
        core.frame["p_up"].to_numpy(), kal.p_up.to_numpy(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        core.frame["sigma_ann"].to_numpy(),
        (daily[sig] * np.sqrt(C.TRADING_DAYS_PER_YEAR)).to_numpy(),
        rtol=0, atol=1e-10,
    )


def test_processed_files_all_exist():
    required = [
        C.DAILY_PARQUET, C.REFERENCE_PARQUET, C.MARKOV_PARQUET,
        C.EPISODES_PARQUET, C.GARCH_PARAMS_PARQUET, C.MANIFEST_PATH,
    ]
    missing = [p.name for p in required if not p.exists()]
    assert not missing, f"missing processed outputs: {missing}"


def test_committed_processed_data_stays_small():
    """The deployed app must load quickly (CLAUDE.md §7)."""
    total = sum(p.stat().st_size for p in C.DATA_PROCESSED.glob("*"))
    assert total < 30 * 1024 ** 2, f"data/processed is {total / 1024 ** 2:.1f} MB"
