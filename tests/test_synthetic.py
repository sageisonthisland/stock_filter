"""CLAUDE.md §5.2 — recovery on synthetic data.

Real data cannot tell us whether the machinery works, because the truth is
unknown. So: simulate returns with a *known* piecewise drift and *known*
GJR-GARCH volatility, then check that the GARCH fit recovers the parameters
approximately and that the Kalman filter tracks the drift with roughly the lag
each trend-memory setting implies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import garch as G
from src import kalman as K

TRUE = dict(mu=0.0, omega=0.012, alpha=0.055, gamma=0.075, beta=0.900, nu=6.0)


def simulate(
    n: int = 16_000,
    drift: np.ndarray | None = None,
    seed: int = 7,
    params: dict | None = None,
) -> tuple[pd.Series, np.ndarray]:
    """Returns (series, true_drift) with GJR-GARCH volatility and t errors."""
    p = {**TRUE, **(params or {})}
    rng = np.random.default_rng(seed)
    if drift is None:
        drift = np.zeros(n)
    # Standardised Student-t innovations (unit variance).
    nu = p["nu"]
    z = rng.standard_t(nu, size=n) / np.sqrt(nu / (nu - 2.0))

    var = np.empty(n)
    ret = np.empty(n)
    var[0] = p["omega"] / (1.0 - p["alpha"] - p["gamma"] / 2.0 - p["beta"])
    ret[0] = drift[0] + np.sqrt(var[0]) * z[0]
    for t in range(1, n):
        eps = ret[t - 1] - drift[t - 1]
        lev = p["alpha"] + (p["gamma"] if eps < 0 else 0.0)
        var[t] = p["omega"] + lev * eps * eps + p["beta"] * var[t - 1]
        ret[t] = drift[t] + np.sqrt(var[t]) * z[t]

    idx = pd.bdate_range("1900-01-01", periods=n)
    return pd.Series(ret, index=idx, name="ret"), drift


def piecewise_drift(n: int, level: float, switch_every: int) -> np.ndarray:
    """Alternating +/- level, flipping every ``switch_every`` days."""
    blocks = np.arange(n) // switch_every
    return np.where(blocks % 2 == 0, level, -level)


# ---------------------------------------------------------------- GARCH

def test_garch_recovers_its_parameters_approximately():
    ret, _ = simulate(n=16_000, seed=11)
    fit = G.fit_gjr(ret)

    assert fit.converged
    assert fit.beta == pytest.approx(TRUE["beta"], abs=0.05)
    assert fit.alpha == pytest.approx(TRUE["alpha"], abs=0.04)
    assert fit.gamma == pytest.approx(TRUE["gamma"], abs=0.05)
    assert fit.persistence == pytest.approx(
        TRUE["alpha"] + TRUE["gamma"] / 2 + TRUE["beta"], abs=0.02
    )
    # The leverage term must be recovered as clearly positive, not just small.
    assert fit.gamma > 0.02
    assert 3.0 < fit.nu < 12.0


def test_filtered_sigma_tracks_the_true_volatility():
    ret, _ = simulate(n=12_000, seed=13)
    fit = G.fit_gjr(ret)
    sigma = G.filter_sigma(ret, fit)

    # Reconstruct the true conditional sigma with the true parameters.
    truth = G.filter_sigma(
        ret,
        G.GJRParams(TRUE["mu"], TRUE["omega"], TRUE["alpha"], TRUE["gamma"],
                    TRUE["beta"], TRUE["nu"]),
    )
    burn = 500
    corr = np.corrcoef(sigma.iloc[burn:], truth.iloc[burn:])[0, 1]
    assert corr > 0.98, f"filtered sigma correlates only {corr:.3f} with the truth"


def test_trailing_percentile_is_approximately_uniform():
    ret, _ = simulate(n=12_000, seed=17)
    fit = G.fit_gjr(ret)
    pct = G.trailing_percentile(G.filter_sigma(ret, fit)).dropna()
    # By construction a trailing rank is uniform-ish; check the quartiles.
    for q in (0.25, 0.50, 0.75):
        assert pct.quantile(q) == pytest.approx(q, abs=0.08)


# ---------------------------------------------------------------- Kalman

def _tracking_lag(n_days: int, level: float = 0.14, seed: int = 23) -> float:
    """Mean days for the filter to cross halfway to the new drift after a flip."""
    n, switch = 12_000, 2_000
    drift = piecewise_drift(n, level, switch)
    ret, _ = simulate(n=n, drift=drift, seed=seed)

    fit = G.fit_gjr(ret)
    sigma = G.filter_sigma(ret, fit)
    sbar = G.trailing_median(sigma)
    res = K.filter_drift(ret, sigma, sbar, n_days)
    beta = res.beta.to_numpy()

    lags: list[int] = []
    for start in range(switch, n - switch, switch):
        old, new = drift[start - 1], drift[start]
        target = (old + new) / 2.0
        segment = beta[start : start + switch]
        crossed = (segment <= target) if new < old else (segment >= target)
        hit = np.flatnonzero(crossed)
        if hit.size:
            lags.append(int(hit[0]))
    assert lags, "the filter never crossed halfway to the new drift"
    return float(np.mean(lags))


@pytest.mark.parametrize("n_days", [63, 126, 252])
def test_kalman_lag_is_of_the_order_of_n(n_days):
    """The filter's memory should be ~N days, so the half-way lag is ~0.7N.

    The band is deliberately loose (a fifth to four times N): the point is that
    the control means what it says about the order of magnitude, not that a
    noisy filter hits an exact half-life.
    """
    lag = _tracking_lag(n_days)
    assert 0.2 * n_days <= lag <= 4.0 * n_days, (
        f"N={n_days} trading days gave a half-way lag of {lag:.0f} days"
    )


def test_longer_memory_lags_more():
    lags = [_tracking_lag(n) for n in (21, 126, 504)]
    assert lags[0] < lags[1] < lags[2], f"lags not monotone in N: {lags}"


def test_kalman_recovers_the_sign_of_a_known_drift():
    n, switch, level = 12_000, 2_000, 0.14
    drift = piecewise_drift(n, level, switch)
    ret, _ = simulate(n=n, drift=drift, seed=29)
    fit = G.fit_gjr(ret)
    sigma = G.filter_sigma(ret, fit)
    sbar = G.trailing_median(sigma)
    res = K.filter_drift(ret, sigma, sbar, 126)

    # Judge away from the switch points, where lag is expected.
    settled = np.zeros(n, dtype=bool)
    for start in range(0, n, switch):
        settled[start + 400 : start + switch] = True
    agree = (np.sign(res.beta.to_numpy()[settled]) == np.sign(drift[settled])).mean()
    assert agree > 0.80, f"sign of the drift recovered only {agree:.0%} of the time"


def test_p_up_is_a_calibrated_probability_under_zero_drift():
    """With no drift at all, P(beta>0) should sit around a half on average."""
    ret, _ = simulate(n=12_000, drift=np.zeros(12_000), seed=31)
    fit = G.fit_gjr(ret)
    sigma = G.filter_sigma(ret, fit)
    sbar = G.trailing_median(sigma)
    res = K.filter_drift(ret, sigma, sbar, 126)
    assert res.p_up.iloc[500:].mean() == pytest.approx(0.5, abs=0.15)


def test_kalman_matches_a_naive_reference_implementation():
    """Guard against a vectorisation or indexing slip in the filter loop."""
    ret, _ = simulate(n=1_500, seed=37)
    fit = G.fit_gjr(ret)
    sigma = G.filter_sigma(ret, fit)
    sbar = G.trailing_median(sigma)
    n_days = 63
    res = K.filter_drift(ret, sigma, sbar, n_days)

    q = (sbar.to_numpy() ** 2) / n_days ** 2
    b, P = 0.0, 1.0
    betas, sds = [], []
    for r_t, s_t, q_t in zip(ret.to_numpy(), sigma.to_numpy(), q):
        P += q_t
        gain = P / (P + s_t ** 2)
        b += gain * (r_t - b)
        P *= 1.0 - gain
        betas.append(b)
        sds.append(np.sqrt(P))

    np.testing.assert_allclose(res.beta.to_numpy(), betas, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.sd.to_numpy(), sds, rtol=0, atol=1e-12)
