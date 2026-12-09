"""Forward outcomes conditional on state, with honest uncertainty (§4.5).

For each day t and horizon h (trading days):

* forward return      ln(P_{t+h} / P_t)
* forward max drawdown  min over s in (t, t+h] of (P_s / P_t - 1)
* crash indicator     forward max drawdown <= -threshold

Days whose window runs past the end of the data are *excluded*, never
truncated, so no horizon is quietly shortened at the end of the sample.

Two things make the uncertainty here unusual, and both are reported rather
than smoothed over:

1. Overlapping windows. Consecutive days share almost all of their forward
   window, so 20,000 daily observations are nothing like 20,000 independent
   ones. Intervals come from a stationary (Politis-Romano) block bootstrap
   with mean block length max(h, 63) applied to the *joint* series of state
   labels and outcomes, which preserves that dependence.
2. Independent episodes. Nearly every crash day in the sample belongs to one
   of a few dozen distinct drawdown episodes. The count of distinct episodes
   behind each cell is reported next to the rate, because that — not the day
   count — is the real sample size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import STATE_ORDER, settings
from .episodes import episode_id_by_day, find_episodes

BASE_ROW = "all days"


@dataclass
class ForwardOutcomes:
    """Per-day forward outcomes over one horizon."""

    fwd_log_ret: pd.Series      # ln(P_{t+h}/P_t)
    fwd_mdd: pd.Series          # negative fraction
    crash: pd.Series            # boolean
    episode_of_trough: pd.Series  # episode id realising the forward minimum, else -1
    horizon_days: int
    crash_threshold: float

    @property
    def valid(self) -> pd.Series:
        return self.fwd_log_ret.notna() & self.fwd_mdd.notna()

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "fwd_log_ret": self.fwd_log_ret,
                "fwd_mdd": self.fwd_mdd,
                "crash": self.crash,
                "episode_of_trough": self.episode_of_trough,
            }
        )


def forward_outcomes(
    close: pd.Series, horizon_days: int, crash_threshold_pct: float
) -> ForwardOutcomes:
    """Compute the three forward quantities and attribute crashes to episodes."""
    px = close.dropna()
    arr = px.to_numpy(dtype="float64")
    n, h = len(arr), int(horizon_days)
    thr = float(crash_threshold_pct) / 100.0

    fwd_ret = np.full(n, np.nan)
    fwd_mdd = np.full(n, np.nan)
    trough_pos = np.full(n, -1, dtype="int64")

    if n > h:
        fwd_ret[: n - h] = np.log(arr[h:] / arr[: n - h])
        # Rolling window over (t, t+h]: a strided view, so no copy is made.
        windows = np.lib.stride_tricks.sliding_window_view(arr[1:], h)
        local_min = windows.min(axis=1)
        local_arg = windows.argmin(axis=1)
        fwd_mdd[: n - h] = local_min / arr[: n - h] - 1.0
        trough_pos[: n - h] = np.arange(n - h) + 1 + local_arg

    crash = fwd_mdd <= -thr

    # Which drawdown episode realised the forward minimum. Episodes are found
    # at the same depth as the crash threshold, so every crash day's trough
    # falls inside one.
    eps = find_episodes(px, min_depth=thr)
    day_episode = episode_id_by_day(px, eps).to_numpy()
    episode_of_trough = np.full(n, -1, dtype="int64")
    hit = crash & (trough_pos >= 0)
    episode_of_trough[hit] = day_episode[trough_pos[hit]]

    idx = px.index
    return ForwardOutcomes(
        fwd_log_ret=pd.Series(fwd_ret, index=idx, name="fwd_log_ret").reindex(close.index),
        fwd_mdd=pd.Series(fwd_mdd, index=idx, name="fwd_mdd").reindex(close.index),
        crash=pd.Series(np.where(np.isnan(fwd_mdd), np.nan, crash), index=idx, name="crash")
        .reindex(close.index),
        episode_of_trough=pd.Series(
            episode_of_trough, index=idx, name="episode_of_trough"
        ).reindex(close.index, fill_value=-1),
        horizon_days=h,
        crash_threshold=thr,
    )


# --------------------------------------------------------------------------
# stationary block bootstrap
# --------------------------------------------------------------------------

def stationary_bootstrap_indices(
    n: int, mean_block: int, rng: np.random.Generator
) -> np.ndarray:
    """One stationary-bootstrap resample of positions 0..n-1.

    Politis & Romano (1994): block lengths are Geometric(p = 1/mean_block), so
    the mean block length is ``mean_block``; blocks start uniformly at random
    and wrap around the end of the series.
    """
    p = 1.0 / max(1, int(mean_block))
    out = np.empty(n, dtype="int64")
    filled = 0
    # Draw lengths in batches; each batch covers ~n positions on average.
    batch = max(8, int(np.ceil(n / mean_block)) + 8)
    while filled < n:
        lengths = rng.geometric(p, size=batch)
        starts = rng.integers(0, n, size=batch)
        total = int(lengths.sum())
        offsets = np.arange(total) - np.repeat(
            np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths
        )
        idx = (np.repeat(starts, lengths) + offsets) % n
        take = min(n - filled, total)
        out[filled : filled + take] = idx[:take]
        filled += take
    return out


@dataclass
class BootstrapCI:
    """Lower/upper bounds per state (plus the base row) for one statistic."""

    lower: dict[str, float]
    upper: dict[str, float]
    n_boot: int
    mean_block: int
    seed: int
    level: float


def _state_codes(state: pd.Series) -> np.ndarray:
    codes = pd.Categorical(state, categories=STATE_ORDER).codes.astype("int64")
    return codes  # -1 where missing


def _group_stats(
    codes: np.ndarray, crash: np.ndarray, ret: np.ndarray, n_states: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Crash rate and median forward return per state, plus the base row."""
    keep = codes >= 0
    c, cr, rt = codes[keep], crash[keep], ret[keep]
    counts = np.bincount(c, minlength=n_states).astype("float64")
    hits = np.bincount(c, weights=cr, minlength=n_states)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(counts > 0, hits / counts, np.nan)
    medians = np.full(n_states, np.nan)
    for g in range(n_states):
        vals = rt[c == g]
        if vals.size:
            medians[g] = np.median(vals)
    base_rate = float(cr.mean()) if cr.size else np.nan
    base_median = float(np.median(rt)) if rt.size else np.nan
    return rates, medians, base_rate, base_median


def bootstrap_cis(
    state: pd.Series,
    outcomes: ForwardOutcomes,
    n_boot: int | None = None,
    seed: int | None = None,
    level: float | None = None,
) -> tuple[BootstrapCI, BootstrapCI]:
    """Block-bootstrap intervals for the crash rate and the median forward return.

    The resample is taken on the joint series — state label, crash indicator
    and forward return move together — so the dependence between a day's state
    and its outcome, and between neighbouring days, is preserved.

    Returns ``(crash_rate_ci, median_return_ci)``. Keys are the state names
    plus ``"all days"``.
    """
    cfg = settings()["bootstrap"]
    n_boot = int(cfg["n_boot"] if n_boot is None else n_boot)
    seed = int(cfg["seed"] if seed is None else seed)
    level = float(cfg["ci"] if level is None else level)
    mean_block = max(int(outcomes.horizon_days), int(cfg["min_mean_block"]))

    ok = outcomes.valid & state.notna()
    codes_all = _state_codes(state[ok])
    crash_all = outcomes.crash[ok].to_numpy(dtype="float64")
    ret_all = outcomes.fwd_log_ret[ok].to_numpy(dtype="float64")
    n = len(codes_all)
    n_states = len(STATE_ORDER)

    rates = np.full((n_boot, n_states), np.nan)
    medians = np.full((n_boot, n_states), np.nan)
    base_rates = np.full(n_boot, np.nan)
    base_medians = np.full(n_boot, np.nan)

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        r, m, br, bm = _group_stats(codes_all[idx], crash_all[idx], ret_all[idx], n_states)
        rates[b] = r
        medians[b] = m
        base_rates[b] = br
        base_medians[b] = bm

    alpha = (1.0 - level) / 2.0
    qs = (100 * alpha, 100 * (1 - alpha))

    def summarize(per_state: np.ndarray, base: np.ndarray) -> BootstrapCI:
        lower: dict[str, float] = {}
        upper: dict[str, float] = {}
        for g, name in enumerate(STATE_ORDER):
            col = per_state[:, g]
            col = col[np.isfinite(col)]
            if col.size:
                lo, hi = np.percentile(col, qs)
                lower[name], upper[name] = float(lo), float(hi)
            else:
                lower[name] = upper[name] = np.nan
        b = base[np.isfinite(base)]
        if b.size:
            lo, hi = np.percentile(b, qs)
            lower[BASE_ROW], upper[BASE_ROW] = float(lo), float(hi)
        else:
            lower[BASE_ROW] = upper[BASE_ROW] = np.nan
        return BootstrapCI(lower, upper, n_boot, mean_block, seed, level)

    return summarize(rates, base_rates), summarize(medians, base_medians)


# --------------------------------------------------------------------------
# panel 5's table
# --------------------------------------------------------------------------

def outcome_table(
    state: pd.Series,
    outcomes: ForwardOutcomes,
    with_ci: bool = True,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """One row per state plus an unconditional base row.

    Columns (percent where marked):

    ``n_days, share, ret_median_pct, ret_p10_pct, ret_p90_pct,
    dd_median_pct, dd_p90_pct, crash_rate, crash_rate_lo, crash_rate_hi,
    n_crash_days, n_episodes, thin``

    ``dd_*`` are drawdown *depths* as positive percentages, so a larger number
    is worse. ``thin`` marks cells resting on fewer distinct crash episodes
    than ``report.min_episodes_flag``.
    """
    ok = outcomes.valid & state.notna()
    st = state[ok]
    ret = outcomes.fwd_log_ret[ok]
    mdd = outcomes.fwd_mdd[ok]
    crash = outcomes.crash[ok].astype(bool)
    episode = outcomes.episode_of_trough[ok]

    min_eps = int(settings()["report"]["min_episodes_flag"])
    total = len(st)

    def row(mask: pd.Series, label: str) -> dict:
        r = ret[mask]
        d = -mdd[mask] * 100.0  # positive depth, percent
        c = crash[mask]
        eps = episode[mask & crash]
        n_eps = int(pd.unique(eps[eps >= 0]).size)
        return {
            "state": label,
            "n_days": int(mask.sum()),
            "share": float(mask.sum()) / total if total else np.nan,
            "ret_median_pct": _pct_from_log(r.median()),
            "ret_p10_pct": _pct_from_log(r.quantile(0.10)),
            "ret_p90_pct": _pct_from_log(r.quantile(0.90)),
            "dd_median_pct": float(d.median()) if len(d) else np.nan,
            "dd_p90_pct": float(d.quantile(0.90)) if len(d) else np.nan,
            "crash_rate": float(c.mean()) if len(c) else np.nan,
            "n_crash_days": int(c.sum()),
            "n_episodes": n_eps,
            "thin": n_eps < min_eps,
        }

    rows = [row(st == name, name) for name in STATE_ORDER]
    rows.append(row(pd.Series(True, index=st.index), BASE_ROW))
    table = pd.DataFrame(rows)

    if with_ci:
        rate_ci, med_ci = bootstrap_cis(state, outcomes, n_boot=n_boot)
        table["crash_rate_lo"] = table["state"].map(rate_ci.lower)
        table["crash_rate_hi"] = table["state"].map(rate_ci.upper)
        table["ret_median_lo_pct"] = table["state"].map(
            {k: _pct_from_log(v) for k, v in med_ci.lower.items()}
        )
        table["ret_median_hi_pct"] = table["state"].map(
            {k: _pct_from_log(v) for k, v in med_ci.upper.items()}
        )
        table.attrs["bootstrap"] = {
            "n_boot": rate_ci.n_boot, "mean_block": rate_ci.mean_block,
            "seed": rate_ci.seed, "level": rate_ci.level,
        }
    else:
        for col in ("crash_rate_lo", "crash_rate_hi",
                    "ret_median_lo_pct", "ret_median_hi_pct"):
            table[col] = np.nan

    table.attrs["horizon_days"] = outcomes.horizon_days
    table.attrs["crash_threshold"] = outcomes.crash_threshold
    return table


def _pct_from_log(log_ret: float) -> float:
    """Log return -> simple total return in percent (monotone, so quantiles map)."""
    if log_ret is None or not np.isfinite(log_ret):
        return np.nan
    return float((np.exp(log_ret) - 1.0) * 100.0)


def base_rate_identity(table: pd.DataFrame) -> tuple[float, float]:
    """(share-weighted average of conditional crash rates, unconditional rate).

    These must agree to numerical precision for every control setting — the
    law of total probability, and the §5.5 integrity test.
    """
    cond = table[table["state"] != BASE_ROW]
    weighted = float((cond["share"] * cond["crash_rate"]).sum())
    base = float(table.loc[table["state"] == BASE_ROW, "crash_rate"].iloc[0])
    return weighted, base
