"""The illustrative rule backtest (CLAUDE.md §4.7, panel 7).

The rule: hold equities unless P(drift > 0) < 0.5 AND the market is turbulent,
in which case hold T-bills. It exists to put a number on what the state map
would have cost and saved, not as a strategy to run. Every known cost is
charged, and the whole parameter grid is reported, never the best cell.

Timing. The signal for day t is computable at the close of day t; the position
changes at the close of day t+1; a position in force from the close of day t+1
earns the return from close t+1 to close t+2. So the weight applied to the
return of day s is the signal from day s-2 — a full day of implementation delay
beyond the signal date, and no same-day execution anywhere.

Returns. Both the strategy and buy-and-hold use the ^GSPC *price* index, so
dividends are excluded from both. That makes the comparison internally
consistent but understates the absolute return of each; the 1988+ ^SP500TR
cross-check on the Rule test page shows roughly how much.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TRADING_DAYS_PER_YEAR
from .kalman import filter_drift

EXECUTION_LAG_DAYS = 2


@dataclass
class BacktestResult:
    weight: pd.Series            # equity weight earning each day's return (1 or 0)
    strat_ret: pd.Series         # net of costs
    bh_ret: pd.Series
    cash_ret: pd.Series
    strat_equity: pd.Series
    bh_equity: pd.Series
    strat_drawdown: pd.Series
    bh_drawdown: pd.Series
    metrics: pd.DataFrame
    switches: pd.DataFrame
    cost_bps: float
    settings: dict = field(default_factory=dict)


def rule_signal(
    p_up: pd.Series, vol_pct: pd.Series, vol_threshold_pct: float
) -> pd.Series:
    """True = the rule wants to be out of equities, computable at that close.

    Strictly boolean: a day whose inputs are missing cannot produce a signal,
    so it reads False (stay invested) rather than NaN. ``run_rule`` restricts
    the sample to post-burn-in days where the inputs do exist, so this only
    governs the very start of the series.
    """
    thr = float(vol_threshold_pct) / 100.0
    known = p_up.notna() & vol_pct.notna()
    out = (p_up < 0.5) & (vol_pct >= thr) & known
    return out.astype(bool).rename("want_out")


def run_rule(
    close: pd.Series,
    p_up: pd.Series,
    vol_pct: pd.Series,
    cash_ret: pd.Series,
    vol_threshold_pct: float,
    cost_bps: float = 10.0,
    valid: pd.Series | None = None,
) -> BacktestResult:
    """Run the rule and buy-and-hold side by side over the valid sample."""
    idx = close.dropna().index
    if valid is not None:
        idx = idx[valid.reindex(idx).fillna(False).to_numpy(dtype=bool)]
    px = close.reindex(idx)

    eq_ret = (px / px.shift(1) - 1.0).rename("bh_ret")
    cash = cash_ret.reindex(idx).fillna(0.0).rename("cash_ret")

    want_out = (
        rule_signal(p_up, vol_pct, vol_threshold_pct)
        .reindex(idx, fill_value=False)
        .astype(bool)
    )
    target = (~want_out).astype("float64")  # 1 = in equities, 0 = T-bills
    weight = target.shift(EXECUTION_LAG_DAYS)
    # Start invested: before the first signal can act, hold the market.
    weight = weight.fillna(1.0).rename("weight")

    turnover = weight.diff().abs().fillna(0.0)
    cost = turnover * (float(cost_bps) / 10_000.0)

    strat_ret = (weight * eq_ret.fillna(0.0) + (1.0 - weight) * cash - cost).rename(
        "strat_ret"
    )
    strat_ret.iloc[0] = 0.0
    bh_ret = eq_ret.fillna(0.0).copy()
    bh_ret.iloc[0] = 0.0

    strat_equity = (1.0 + strat_ret).cumprod().rename("strat_equity")
    bh_equity = (1.0 + bh_ret).cumprod().rename("bh_equity")

    switches = _switch_table(weight, eq_ret, strat_ret)
    metrics = _metrics_table(strat_ret, bh_ret, weight, switches)

    return BacktestResult(
        weight=weight,
        strat_ret=strat_ret,
        bh_ret=bh_ret,
        cash_ret=cash,
        strat_equity=strat_equity,
        bh_equity=bh_equity,
        strat_drawdown=_drawdown(strat_equity),
        bh_drawdown=_drawdown(bh_equity),
        metrics=metrics,
        switches=switches,
        cost_bps=float(cost_bps),
        settings={
            "vol_threshold_pct": vol_threshold_pct,
            "cost_bps": cost_bps,
            "execution_lag_days": EXECUTION_LAG_DAYS,
            "start": idx[0] if len(idx) else None,
            "end": idx[-1] if len(idx) else None,
        },
    )


def _drawdown(equity: pd.Series) -> pd.Series:
    return (equity / equity.cummax() - 1.0).rename("drawdown")


def _switch_table(
    weight: pd.Series, eq_ret: pd.Series, strat_ret: pd.Series, window: int = 20
) -> pd.DataFrame:
    """Every position change, with what the market did over the next 20 days.

    This is the whipsaw / missed-rebound ledger: after an exit, a rising market
    is money forgone; after a re-entry, a falling market is money lost.
    """
    change = weight.diff()
    dates = weight.index[(change != 0) & change.notna()]
    rows: list[dict] = []
    positions = {d: i for i, d in enumerate(weight.index)}
    mkt = eq_ret.fillna(0.0).to_numpy()
    strat = strat_ret.fillna(0.0).to_numpy()
    for d in dates:
        i = positions[d]
        hi = min(len(mkt), i + window)
        rows.append(
            {
                "date": d,
                "direction": "exit" if weight.loc[d] == 0 else "re-entry",
                "market_next20_pct": float(np.prod(1.0 + mkt[i:hi]) - 1.0) * 100.0,
                "strategy_next20_pct": float(np.prod(1.0 + strat[i:hi]) - 1.0) * 100.0,
                "n_days": hi - i,
            }
        )
    return pd.DataFrame(rows)


def _metrics_table(
    strat_ret: pd.Series, bh_ret: pd.Series, weight: pd.Series, switches: pd.DataFrame
) -> pd.DataFrame:
    def block(ret: pd.Series, label: str) -> dict:
        equity = (1.0 + ret).cumprod()
        years = len(ret) / TRADING_DAYS_PER_YEAR
        cagr = equity.iloc[-1] ** (1.0 / years) - 1.0 if years > 0 else np.nan
        # Rolling 252-day compounded return, via log sums so the whole grid
        # stays fast enough for live re-rendering.
        roll = np.expm1(
            np.log1p(ret).rolling(TRADING_DAYS_PER_YEAR).sum()
        )
        return {
            "series": label,
            "CAGR %": 100.0 * float(cagr),
            "Volatility % p.a.": 100.0 * float(ret.std(ddof=0) * np.sqrt(TRADING_DAYS_PER_YEAR)),
            "Max drawdown %": 100.0 * float(_drawdown(equity).min()),
            "Worst 12-month return %": 100.0 * float(roll.min()),
            "Total growth (x)": float(equity.iloc[-1]),
        }

    rows = [block(strat_ret, "Rule"), block(bh_ret, "Buy and hold")]
    table = pd.DataFrame(rows).set_index("series")

    exits = switches[switches["direction"] == "exit"]
    entries = switches[switches["direction"] == "re-entry"]
    table.loc["Rule", "% time out of market"] = 100.0 * float((weight == 0).mean())
    table.loc["Buy and hold", "% time out of market"] = 0.0
    table.loc["Rule", "Switches"] = float(len(switches))
    table.loc["Buy and hold", "Switches"] = 0.0
    table.loc["Rule", "Avg market return next 20d after exit %"] = (
        float(exits["market_next20_pct"].mean()) if len(exits) else np.nan
    )
    table.loc["Rule", "Avg market return next 20d after re-entry %"] = (
        float(entries["market_next20_pct"].mean()) if len(entries) else np.nan
    )
    return table


# --------------------------------------------------------------------------
# robustness grid (panel 7)
# --------------------------------------------------------------------------

def robustness_grid(
    close: pd.Series,
    returns: pd.Series,
    sigma: pd.Series,
    sigma_bar: pd.Series,
    vol_pct: pd.Series,
    cash_ret: pd.Series,
    memory_options: dict[str, int],
    threshold_options: list[int],
    cost_bps: float = 10.0,
    valid: pd.Series | None = None,
) -> pd.DataFrame:
    """Run the rule across the whole N x vol-threshold grid.

    Reported in full so the reader sees the surface rather than a cherry-picked
    point (CLAUDE.md §8).
    """
    rows: list[dict] = []
    for label, n_days in memory_options.items():
        kal = filter_drift(returns, sigma, sigma_bar, n_days)
        for thr in threshold_options:
            res = run_rule(
                close, kal.p_up, vol_pct, cash_ret,
                vol_threshold_pct=thr, cost_bps=cost_bps, valid=valid,
            )
            m = res.metrics.loc["Rule"]
            bh = res.metrics.loc["Buy and hold"]
            rows.append(
                {
                    "trend_memory": label,
                    "trend_memory_days": n_days,
                    "vol_threshold_pct": thr,
                    "CAGR %": m["CAGR %"],
                    "CAGR minus buy-and-hold (pp)": m["CAGR %"] - bh["CAGR %"],
                    "Max drawdown %": m["Max drawdown %"],
                    "Max drawdown saved (pp)": m["Max drawdown %"] - bh["Max drawdown %"],
                    "Volatility % p.a.": m["Volatility % p.a."],
                    "Worst 12-month return %": m["Worst 12-month return %"],
                    "% time out of market": m["% time out of market"],
                    "Switches": m["Switches"],
                }
            )
    return pd.DataFrame(rows)
