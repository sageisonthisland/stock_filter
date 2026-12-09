"""Trend: a Kalman filter on the drift of returns (CLAUDE.md §4.2).

    r_t = beta_t + sigma_t * e_t,   e_t ~ N(0, 1)
    beta_t = beta_{t-1} + eta_t,    eta_t ~ N(0, q)

A local-level (random-walk) state with a *time-varying* observation variance
R_t = sigma_t^2 taken from §4.1. Filtered (causal) only:

    predict:  P <- P + q
    gain:     K = P / (P + sigma_t^2)
    update:   b <- b + K * (r_t - b);   P <- (1 - K) * P

Why the drift of returns and not the level of log price
-------------------------------------------------------
A local-level model on log price asks "how much of today's price is noise?"
For an index that is close to a random walk the answer the likelihood gives is
"almost none" — the estimated observation variance collapses towards zero, the
filter sets its gain to ~1, and the "denoised" log price is the log price back
again. Nothing is learned. The quantity that *is* hidden and slow-moving is the
drift, so that is what we filter, with the volatility model supplying the
observation noise instead of estimating it.

Mapping the trend-memory control to q
-------------------------------------
q = sigma_bar_t^2 / N^2 where sigma_bar_t is the trailing (expanding) median of
sigma. In steady state the local-level gain solves
K^2 sigma^2 + q K - q = 0, so for q << sigma^2, K ~= sqrt(q)/sigma =
sigma_bar/(N sigma) ~= 1/N when volatility is near its typical level. A gain of
1/N means the filter's exponential memory is about N days — which is exactly
what the control promises. Using the *trailing* median rather than a single
full-sample number keeps the mapping causal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import TRADING_DAYS_PER_YEAR


@dataclass
class KalmanResult:
    """Filtered drift and the quantities derived from it.

    All series are indexed like the input. ``beta`` and ``sd`` are in percent
    per day (the units of r_t); ``beta_ann`` is percent per year.
    """

    beta: pd.Series
    sd: pd.Series
    z: pd.Series
    p_up: pd.Series
    q: pd.Series

    @property
    def beta_ann(self) -> pd.Series:
        return (self.beta * TRADING_DAYS_PER_YEAR).rename("beta_ann")

    @property
    def sd_ann(self) -> pd.Series:
        return (self.sd * TRADING_DAYS_PER_YEAR).rename("sd_ann")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "beta": self.beta, "beta_ann": self.beta_ann,
                "sd": self.sd, "sd_ann": self.sd_ann,
                "z": self.z, "p_up": self.p_up, "q": self.q,
            }
        )


def q_from_memory(sigma_bar: pd.Series | np.ndarray, n_days: int) -> np.ndarray:
    """q_t = sigma_bar_t^2 / N^2 (see module docstring)."""
    sb = np.asarray(sigma_bar, dtype="float64")
    return (sb * sb) / float(n_days) ** 2


def _filter_core(
    r: np.ndarray, var_obs: np.ndarray, q: np.ndarray, b0: float, p0: float
) -> tuple[np.ndarray, np.ndarray]:
    n = r.shape[0]
    beta = np.empty(n)
    pvar = np.empty(n)
    b, P = b0, p0
    for t in range(n):
        P = P + q[t]
        rt, vt = r[t], var_obs[t]
        if np.isfinite(rt) and np.isfinite(vt) and vt > 0.0:
            K = P / (P + vt)
            b = b + K * (rt - b)
            P = (1.0 - K) * P
        beta[t] = b
        pvar[t] = P
    return beta, pvar


def filter_drift(
    returns: pd.Series,
    sigma: pd.Series,
    sigma_bar: pd.Series,
    n_days: int,
    b0: float = 0.0,
    p0: float = 1.0,
) -> KalmanResult:
    """Run the filter and return beta_hat, sd, z and P(beta_t > 0).

    ``b0 = 0, p0 = 1`` is diffuse relative to a daily drift of order 0.03%, and
    its influence is gone long before the burn-in period ends (§4.2).
    """
    idx = returns.index
    sigma = sigma.reindex(idx)
    sigma_bar = sigma_bar.reindex(idx)

    r = returns.to_numpy(dtype="float64")
    var_obs = np.square(sigma.to_numpy(dtype="float64"))
    q = q_from_memory(sigma_bar.to_numpy(dtype="float64"), n_days)
    # Before sigma_bar exists there is nothing to scale q by; hold the state
    # still rather than inventing a value (burn-in covers this).
    q = np.where(np.isfinite(q), q, 0.0)

    beta, pvar = _filter_core(r, var_obs, q, b0, p0)

    beta_s = pd.Series(beta, index=idx, name="beta")
    sd_s = pd.Series(np.sqrt(pvar), index=idx, name="sd")
    z_s = (beta_s / sd_s).rename("z")
    p_up = pd.Series(norm.cdf(z_s.to_numpy()), index=idx, name="p_up")
    return KalmanResult(
        beta=beta_s, sd=sd_s, z=z_s, p_up=p_up,
        q=pd.Series(q, index=idx, name="q"),
    )


def smooth_drift(result: KalmanResult, sigma: pd.Series, n_days: int) -> pd.Series:
    """Rauch-Tung-Striebel smoothed drift — HINDSIGHT ONLY.

    Uses the whole sample at every date, so it must never feed a state label,
    a forward-outcome table, or the backtest (CLAUDE.md §4.2). Provided only so
    the Methods page can show how much of the filtered wiggle is lag.
    """
    beta = result.beta.to_numpy(dtype="float64")
    pvar = result.sd.to_numpy(dtype="float64") ** 2
    q = result.q.to_numpy(dtype="float64")
    n = len(beta)
    out = np.empty(n)
    out[-1] = beta[-1]
    for t in range(n - 2, -1, -1):
        p_pred = pvar[t] + q[t + 1]
        gain = pvar[t] / p_pred if p_pred > 0 else 0.0
        out[t] = beta[t] + gain * (out[t + 1] - beta[t])
    return pd.Series(out, index=result.beta.index, name="beta_smoothed")
