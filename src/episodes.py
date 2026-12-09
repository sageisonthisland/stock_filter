"""Drawdown episodes (CLAUDE.md §4.6) and the episode map used for counting.

An episode runs from a running-maximum close (the peak) through the lowest
close before the series first closes back at or above that peak (the recovery).
Depth is trough/peak - 1. Only closes are used: no intraday lows, so depths are
close-to-close and slightly shallower than the headline figures quoted for
1929 or 2020.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def find_episodes(close: pd.Series, min_depth: float = 0.10) -> pd.DataFrame:
    """Peak-to-trough drawdown episodes at least ``min_depth`` deep.

    ``min_depth`` is a positive fraction (0.20 = 20%). Columns:

    ``peak_date, peak, trough_date, trough, depth, recovery_date,
    days_to_trough, days_to_recover, recovered``

    where the day counts are trading days (rows), and ``recovered`` is False
    for an episode still underwater at the end of the sample.
    """
    px = close.dropna()
    values = px.to_numpy(dtype="float64")
    n = len(values)
    if n == 0:
        return _empty_episodes()

    rows: list[dict] = []
    peak_i = 0
    trough_i = 0
    for i in range(1, n):
        if values[i] >= values[peak_i]:
            depth = values[trough_i] / values[peak_i] - 1.0
            if depth <= -min_depth:
                rows.append(
                    {"peak_i": peak_i, "trough_i": trough_i, "recovery_i": i}
                )
            peak_i = i
            trough_i = i
        elif values[i] < values[trough_i]:
            trough_i = i

    # A drawdown still open at the end of the sample.
    depth = values[trough_i] / values[peak_i] - 1.0
    if depth <= -min_depth:
        rows.append({"peak_i": peak_i, "trough_i": trough_i, "recovery_i": -1})

    if not rows:
        return _empty_episodes()

    idx = px.index
    out = pd.DataFrame(rows)
    out["peak_date"] = idx[out["peak_i"].to_numpy()]
    out["trough_date"] = idx[out["trough_i"].to_numpy()]
    out["peak"] = values[out["peak_i"].to_numpy()]
    out["trough"] = values[out["trough_i"].to_numpy()]
    out["depth"] = out["trough"] / out["peak"] - 1.0
    out["recovered"] = out["recovery_i"] >= 0
    out["recovery_date"] = pd.NaT
    rec = out["recovery_i"] >= 0
    out.loc[rec, "recovery_date"] = idx[out.loc[rec, "recovery_i"].to_numpy()]
    out["days_to_trough"] = out["trough_i"] - out["peak_i"]
    out["days_to_recover"] = np.where(
        rec, out["recovery_i"] - out["trough_i"], -1
    )
    out["episode_id"] = np.arange(len(out))
    cols = [
        "episode_id", "peak_date", "peak", "trough_date", "trough", "depth",
        "recovery_date", "days_to_trough", "days_to_recover", "recovered",
        "peak_i", "trough_i", "recovery_i",
    ]
    return out[cols].sort_values("peak_date", ignore_index=True)


def _empty_episodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_id": pd.Series(dtype="int64"),
            "peak_date": pd.Series(dtype="datetime64[ns]"),
            "peak": pd.Series(dtype="float64"),
            "trough_date": pd.Series(dtype="datetime64[ns]"),
            "trough": pd.Series(dtype="float64"),
            "depth": pd.Series(dtype="float64"),
            "recovery_date": pd.Series(dtype="datetime64[ns]"),
            "days_to_trough": pd.Series(dtype="int64"),
            "days_to_recover": pd.Series(dtype="int64"),
            "recovered": pd.Series(dtype="bool"),
            "peak_i": pd.Series(dtype="int64"),
            "trough_i": pd.Series(dtype="int64"),
            "recovery_i": pd.Series(dtype="int64"),
        }
    )


def first_cross_dates(
    close: pd.Series, episodes: pd.DataFrame, level: float = 0.10
) -> pd.Series:
    """For each episode, the first date it was ``level`` below its peak.

    Answers "did the state map flag trouble before, at, or only after the
    start?" (panel 6) — the state on the day the decline first became visible
    as a 10% fall, not just at the peak itself.
    """
    px = close.dropna()
    values = px.to_numpy(dtype="float64")
    out: list[pd.Timestamp | None] = []
    for peak_i, trough_i, peak in zip(
        episodes["peak_i"], episodes["trough_i"], episodes["peak"]
    ):
        seg = values[peak_i : trough_i + 1] / peak - 1.0
        hit = np.flatnonzero(seg <= -level)
        out.append(px.index[peak_i + hit[0]] if hit.size else None)
    return pd.Series(out, index=episodes.index, name=f"first_{int(level * 100)}pct_date")


def episode_id_by_day(close: pd.Series, episodes: pd.DataFrame) -> pd.Series:
    """Map each day to the episode whose peak-to-trough stretch contains it.

    Used to count *distinct* crash episodes behind a conditional rate (§4.5).
    Days outside any episode get -1. Where episodes nest (a deeper drawdown
    inside a longer one cannot happen by construction, but adjacent ones can
    share a boundary day) the later episode wins.
    """
    px = close.dropna()
    ids = np.full(len(px), -1, dtype="int64")
    for eid, peak_i, trough_i in zip(
        episodes["episode_id"], episodes["peak_i"], episodes["trough_i"]
    ):
        ids[int(peak_i) : int(trough_i) + 1] = int(eid)
    return pd.Series(ids, index=px.index, name="episode_id").reindex(
        close.index, fill_value=-1
    )


def drawdown_series(close: pd.Series) -> pd.Series:
    """Running drawdown from the all-time closing high (negative fraction)."""
    px = close.dropna()
    peak = px.cummax()
    return (px / peak - 1.0).reindex(close.index).rename("drawdown")


def summarize_episodes(
    episodes: pd.DataFrame,
    close: pd.Series,
    state: pd.Series | None = None,
    level: float = 0.10,
) -> pd.DataFrame:
    """Panel 6's table: one row per episode with the state at key moments."""
    out = episodes.copy()
    out["first_cross_date"] = first_cross_dates(close, episodes, level=level)
    if state is not None:
        state_at = state.reindex(close.dropna().index)
        out["state_at_peak"] = [
            _lookup(state_at, d) for d in out["peak_date"]
        ]
        out["state_at_cross"] = [
            _lookup(state_at, d) for d in out["first_cross_date"]
        ]
        out["state_at_trough"] = [
            _lookup(state_at, d) for d in out["trough_date"]
        ]
    out["days_peak_to_cross"] = [
        _tradingdays(close, a, b) for a, b in zip(out["peak_date"], out["first_cross_date"])
    ]
    return out


def _lookup(series: pd.Series, date) -> object:
    if date is None or pd.isna(date) or date not in series.index:
        return None
    value = series.loc[date]
    return None if pd.isna(value) else value


def _tradingdays(close: pd.Series, a, b) -> float:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return np.nan
    idx = close.dropna().index
    try:
        return float(idx.get_loc(b) - idx.get_loc(a))
    except KeyError:
        return np.nan
