"""Volatility: GJR-GARCH(1,1) with Student-t errors, plus EWMA (CLAUDE.md §4.1).

    sigma_t^2 = omega + (alpha + gamma * 1[r_{t-1} < 0]) * r_{t-1}^2 + beta * sigma_{t-1}^2

with a constant mean. Returns r_t are in percent.

Design note — why the filter is written here rather than taken from ``arch``:
the recursion above is causal by construction (sigma_t depends only on
r_{t-1} and sigma_{t-1}), but ``arch``'s convenience paths initialise the
recursion from a backcast computed over whichever array you hand them. Feeding
the full history in would leak end-of-sample information into the first
observations. So ``arch`` is used for exactly one thing — maximum-likelihood
estimation on a window — and the forward filter is run here, explicitly, from a
stated initial condition. That also makes the walk-forward parameter switch
trivial and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TRADING_DAYS_PER_YEAR

PARAM_NAMES = ("mu", "omega", "alpha", "gamma", "beta", "nu")

# A calendar year with at least this many trading days counts as a full year
# when sizing the first fit window.
MIN_DAYS_FULL_YEAR = 200


@dataclass(frozen=True)
class GJRParams:
    """Fitted GJR-GARCH(1,1)-t parameters and the window they came from."""

    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    fit_start: pd.Timestamp | None = None
    fit_end: pd.Timestamp | None = None
    n_obs: int = 0
    converged: bool = True

    def as_dict(self) -> dict[str, float | str | int | bool]:
        return {
            "mu": self.mu, "omega": self.omega, "alpha": self.alpha,
            "gamma": self.gamma, "beta": self.beta, "nu": self.nu,
            "fit_start": self.fit_start, "fit_end": self.fit_end,
            "n_obs": self.n_obs, "converged": self.converged,
        }

    @property
    def persistence(self) -> float:
        """alpha + gamma/2 + beta, assuming negative returns half the time."""
        return self.alpha + self.gamma / 2.0 + self.beta

    @property
    def uncond_var(self) -> float:
        """Unconditional variance implied by the parameters."""
        denom = 1.0 - self.persistence
        if denom <= 1e-8:
            return float("nan")
        return self.omega / denom


# --------------------------------------------------------------------------
# estimation
# --------------------------------------------------------------------------

def fit_gjr(returns: pd.Series) -> GJRParams:
    """Maximum-likelihood GJR-GARCH(1,1)-t fit on ``returns`` (percent)."""
    from arch import arch_model

    clean = returns.dropna()
    model = arch_model(clean, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
    res = model.fit(disp="off", show_warning=False, options={"maxiter": 2000})
    p = res.params
    return GJRParams(
        mu=float(p.get("mu", 0.0)),
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        gamma=float(p["gamma[1]"]),
        beta=float(p["beta[1]"]),
        nu=float(p.get("nu", np.nan)),
        fit_start=clean.index[0],
        fit_end=clean.index[-1],
        n_obs=len(clean),
        converged=bool(getattr(res, "convergence_flag", 0) == 0),
    )


# --------------------------------------------------------------------------
# the filter
# --------------------------------------------------------------------------

def _filter_core(
    r: np.ndarray,
    mu: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    var0: float,
) -> np.ndarray:
    """Run the GJR variance recursion with (possibly) time-varying parameters.

    ``mu[t] .. beta[t]`` are the parameters *in force at time t*; each is used
    with ``r[t-1]`` and ``sigma2[t-1]``, so nothing at time t uses information
    dated t or later. Returns the variance path (percent^2).
    """
    n = r.shape[0]
    var = np.empty(n, dtype=np.float64)
    var[0] = var0
    for t in range(1, n):
        eps = r[t - 1] - mu[t]
        shock = eps * eps
        lev = alpha[t] + (gamma[t] if eps < 0.0 else 0.0)
        var[t] = omega[t] + lev * shock + beta[t] * var[t - 1]
        if not np.isfinite(var[t]) or var[t] <= 0.0:
            var[t] = var[t - 1]
    return var


def filter_sigma(returns: pd.Series, params: GJRParams, var0: float | None = None) -> pd.Series:
    """Filter sigma_t with one fixed parameter set (percent, daily)."""
    r = returns.to_numpy(dtype="float64")
    r = np.nan_to_num(r, nan=0.0)
    n = len(r)
    ones = np.ones(n)
    v0 = var0 if var0 is not None else params.uncond_var
    if not np.isfinite(v0) or v0 <= 0:
        v0 = float(np.nanvar(r[: min(n, 252)]))
    var = _filter_core(
        r, params.mu * ones, params.omega * ones, params.alpha * ones,
        params.gamma * ones, params.beta * ones, v0,
    )
    return pd.Series(np.sqrt(var), index=returns.index, name="sigma")


@dataclass
class WalkForwardResult:
    sigma: pd.Series
    params: list[GJRParams] = field(default_factory=list)
    burn_in_end: pd.Timestamp | None = None
    schedule: pd.DataFrame | None = None


def walk_forward_sigma(
    returns: pd.Series,
    min_fit_years: int = 5,
    progress: bool = False,
) -> WalkForwardResult:
    """Walk-forward sigma_t: refit each year-end on an expanding window (§4.1).

    The schedule is:

    * the first fit uses the first ``min_fit_years`` calendar years of data and
      is applied to the following calendar year;
    * thereafter, the fit made on data through 31 Dec of year Y is applied to
      every day of year Y+1;
    * the last fit (through the most recent year-end) covers the current,
      incomplete year.

    Causality. Every day t is filtered with a parameter set estimated on data
    ending strictly before the start of t's calendar year, and the variance
    recursion itself uses only r_{t-1} and sigma_{t-1}. So appending future
    data cannot change sigma_t.

    Burn-in. Days inside the first fit window get *some* sigma — the recursion
    has to start somewhere — using that first parameter set, which was
    estimated on those same days. That is the one place look-ahead exists, and
    it is why ``burn_in_end`` is returned and why §4.1 excludes those years
    from every statistic. The value is deterministic given the full history, so
    truncation invariance still holds for all t after burn-in.
    """
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("no returns to filter")

    years = clean.index.year.to_numpy()
    uniq_years = np.unique(years)

    # First fit window: through the year-end that completes `min_fit_years`
    # *full* calendar years of data. A year counts as full if it carries at
    # least `MIN_DAYS_FULL_YEAR` trading days, so a stub first year (the index
    # series begins on 30 December 1927) is not counted as one of the five and
    # a 2-day shortfall against a date offset does not silently cost a whole
    # extra year of burn-in.
    counts = pd.Series(years).value_counts().sort_index()
    full_years = [int(y) for y, n in counts.items() if n >= MIN_DAYS_FULL_YEAR]
    if len(full_years) <= min_fit_years:
        raise ValueError(
            f"need more than {min_fit_years} full years of returns; got "
            f"{len(full_years)} between {clean.index[0]:%Y-%m-%d} and "
            f"{clean.index[-1]:%Y-%m-%d}"
        )
    first_fit_year = full_years[min_fit_years - 1]
    if first_fit_year >= int(uniq_years[-1]):
        raise ValueError("no data after the first fit window")
    burn_in_end = clean.index[years <= first_fit_year][-1]

    # Refit at every year-end from the first window onward that has a
    # following year to be applied to.
    fit_years = [int(y) for y in uniq_years
                 if first_fit_year <= y < int(uniq_years[-1])]

    fits: dict[int, GJRParams] = {}
    for y in fit_years:
        window = clean[years <= y]
        if progress:
            print(f"    GARCH fit through {y}: {len(window):,} obs", flush=True)
        fits[y] = fit_gjr(window)

    # Parameters in force on each day: year Y uses the fit through Y-1, except
    # burn-in days, which use the first fit.
    applied_year = np.where(years <= first_fit_year, first_fit_year, years - 1)
    applied_year = np.clip(applied_year, first_fit_year, max(fit_years))

    n = len(clean)
    arrs = {name: np.full(n, np.nan) for name in ("mu", "omega", "alpha", "gamma", "beta")}
    for y, prm in fits.items():
        mask = applied_year == y
        if not mask.any():
            continue
        arrs["mu"][mask] = prm.mu
        arrs["omega"][mask] = prm.omega
        arrs["alpha"][mask] = prm.alpha
        arrs["gamma"][mask] = prm.gamma
        arrs["beta"][mask] = prm.beta

    if any(np.isnan(a).any() for a in arrs.values()):
        missing = sorted(set(applied_year[np.isnan(arrs["omega"])]))
        raise RuntimeError(f"no fitted parameters in force for years {missing}")

    first = fits[first_fit_year]
    var0 = first.uncond_var
    if not np.isfinite(var0) or var0 <= 0:
        var0 = float(np.nanvar(clean.to_numpy()[: min(n, 252)]))

    var = _filter_core(
        clean.to_numpy(dtype="float64"),
        arrs["mu"], arrs["omega"], arrs["alpha"], arrs["gamma"], arrs["beta"], var0,
    )
    sigma = pd.Series(np.sqrt(var), index=clean.index, name="sigma_garch_wf")

    schedule = pd.DataFrame(
        {
            "applied_year": [int(y) for y in fits],
            "fit_end": [fits[y].fit_end for y in fits],
            "n_obs": [fits[y].n_obs for y in fits],
            "converged": [fits[y].converged for y in fits],
        }
    ).sort_values("applied_year", ignore_index=True)

    return WalkForwardResult(
        sigma=sigma.reindex(returns.index),
        params=[fits[y] for y in sorted(fits)],
        burn_in_end=burn_in_end,
        schedule=schedule,
    )


def full_sample_sigma(returns: pd.Series) -> tuple[pd.Series, GJRParams]:
    """One fit on the whole history, then filter (§4.1).

    A mild look-ahead: today's sigma depends on parameters estimated partly
    from the future. Offered as a UI alternative and labelled as such.
    """
    clean = returns.dropna()
    params = fit_gjr(clean)
    sigma = filter_sigma(clean, params).rename("sigma_garch_fs")
    return sigma.reindex(returns.index), params


def ewma_sigma(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA: sigma_t^2 = lam*sigma_{t-1}^2 + (1-lam)*r_{t-1}^2.

    Fully causal, initialised at ``r_0^2``, which washes out geometrically well
    inside the burn-in period.
    """
    clean = returns.dropna()
    r = clean.to_numpy(dtype="float64")
    n = len(r)
    var = np.empty(n)
    var[0] = r[0] ** 2 if np.isfinite(r[0]) and r[0] != 0 else float(np.nanvar(r[:252]))
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    out = pd.Series(np.sqrt(var), index=clean.index, name="sigma_ewma")
    return out.reindex(returns.index)


# --------------------------------------------------------------------------
# trailing statistics of sigma
# --------------------------------------------------------------------------

def trailing_percentile(sigma: pd.Series, min_obs: int = 252) -> pd.Series:
    """Percentile of sigma_t within sigma_1..sigma_t (expanding) — §4.1.

    Never full-sample: at each date the reference distribution is only the
    history up to and including that date. Ties get the average rank. Values
    are in [0, 1]; NaN until ``min_obs`` observations exist.
    """
    clean = sigma.dropna()
    ranks = clean.expanding().rank(pct=True, method="average")
    count = np.arange(1, len(clean) + 1)
    ranks[count < min_obs] = np.nan
    return ranks.reindex(sigma.index).rename(f"volpct_{sigma.name}")


def trailing_median(sigma: pd.Series, min_obs: int = 252) -> pd.Series:
    """Expanding median of sigma_t, used for the Kalman q mapping (§4.2)."""
    clean = sigma.dropna()
    med = clean.expanding(min_periods=min(min_obs, len(clean))).median()
    med = med.bfill()  # only affects the first min_obs days, inside burn-in
    return med.reindex(sigma.index).rename(f"sbar_{sigma.name}")


def annualize(sigma_daily_pct: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Daily percent sigma -> annualised percent."""
    return sigma_daily_pct * np.sqrt(TRADING_DAYS_PER_YEAR)
