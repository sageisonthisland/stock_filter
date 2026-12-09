#!/usr/bin/env python3
"""Render every figure to a standalone HTML file, for eyeballing or sharing.

Useful for reviewing chart layout without starting the app, and as the input to
a headless-browser screenshot:

    python scripts/render_charts.py --out build/charts
    firefox --headless --window-size=1500,560 \
        --screenshot build/charts/01_overview.png build/charts/01_overview.html

Plotly's own static export (kaleido) needs Chrome specifically, so HTML plus
whatever browser is already installed is the portable route.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import backtest as Bk  # noqa: E402
from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import episodes as EP  # noqa: E402
from src import kalman as K  # noqa: E402
from src import outcomes as O  # noqa: E402
from src import plots as P  # noqa: E402
from src import states as S  # noqa: E402

PLOTLY_JS = "https://cdn.plot.ly/plotly-3.1.0.min.js"


def build_figures() -> list[tuple[str, object, tuple[int, int]]]:
    daily = pd.read_parquet(C.DAILY_PARQUET)
    for col in daily.columns:
        if col.startswith(("sigma_", "volpct_", "sbar_", "p_high_vol")):
            daily[col] = daily[col].astype("float64")

    defaults = C.default_controls()
    sig, pct, sbar = C.VOL_SOURCE_COLUMNS[defaults["vol_source"]]
    kal = K.filter_drift(
        daily["ret"], daily[sig], daily[sbar], defaults["trend_memory_days"]
    )
    valid = ~daily["is_burnin"]
    state = S.classify(kal.p_up, daily[pct], defaults["vol_threshold_pct"], valid=valid)
    burn = daily.index[daily["is_burnin"]].max()

    frame = pd.DataFrame(
        {
            "close": daily["close"], "state": state, "p_up": kal.p_up, "z": kal.z,
            "sigma_ann": daily[sig] * np.sqrt(C.TRADING_DAYS_PER_YEAR),
            "vol_pct": daily[pct], "beta_ann": kal.beta_ann, "sd_ann": kal.sd_ann,
        }
    )
    if "p_high_vol_wf" in daily:
        frame["p_high_vol"] = daily["p_high_vol_wf"]

    flag, _ = D.recession_flag(daily.index)
    spans = D.recession_spans(flag)

    out = O.forward_outcomes(
        daily["close"], defaults["horizon_days"], defaults["crash_threshold_pct"]
    )
    table = O.outcome_table(state, out)
    grid_vals, counts = S.continuous_grid(
        kal.p_up.where(valid), daily[pct].where(valid),
        out.crash.where(out.valid).astype("float64"),
    )
    bt = Bk.run_rule(
        daily["close"], kal.p_up, daily[pct], daily["cash_ret"],
        defaults["vol_threshold_pct"], defaults["cost_bps"], valid=valid,
    )
    grid = Bk.robustness_grid(
        daily["close"], daily["ret"], daily[sig], daily[sbar], daily[pct],
        daily["cash_ret"], C.control("trend_memory")["options"],
        list(C.control("vol_threshold_pct")["options"]),
        defaults["cost_bps"], valid=valid,
    )
    eps = EP.find_episodes(daily["close"], min_depth=0.20)
    memory_order = list(C.control("trend_memory")["options"].keys())

    return [
        ("01_overview",
         P.overview_chart(frame, recessions=spans, burn_in_end=burn,
                          title="1 - The market, shaded by state"), (1500, 560)),
        ("02_volatility",
         P.volatility_chart(frame, defaults["vol_threshold_pct"], burn_in_end=burn,
                            title="2 - Volatility, relative to its own past"), (1500, 500)),
        ("03_trend",
         P.trend_chart(frame, burn_in_end=burn,
                       title="3 - Trend: filtered drift and P(drift > 0)"), (1500, 500)),
        ("04_state_map",
         P.state_map(frame["vol_pct"], frame["p_up"], defaults["vol_threshold_pct"],
                     current=(frame.index[-1], float(frame["vol_pct"].iloc[-1]),
                              float(frame["p_up"].iloc[-1])),
                     title="4 - The state map"), (820, 500)),
        ("05_continuous",
         P.continuous_heatmap(grid_vals, counts, "P(fall 20%+), %",
                              title="The same space without the hard cuts"), (820, 460)),
        ("06_crash_probability",
         P.crash_probability_chart(table, defaults["crash_threshold_pct"],
                                   defaults["horizon_label"],
                                   title="P(fall of 20%+ within 6 months) by state"), (880, 440)),
        ("07_forward_return",
         P.forward_return_chart(table, defaults["horizon_label"],
                                title="Total return over the following 6 months"), (880, 380)),
        ("08_drawdowns",
         P.drawdown_chart(eps, daily["close"],
                          title="Drawdown from the prior all-time closing high"), (1500, 380)),
        ("09_equity",
         P.equity_chart(bt.strat_equity, bt.bh_equity, bt.strat_drawdown,
                        bt.bh_drawdown, title="Rule vs buy-and-hold"), (1500, 520)),
        ("10_robustness",
         P.robustness_heatmap(grid, "CAGR minus buy-and-hold (pp)", memory_order,
                              title="CAGR minus buy-and-hold (pp), whole grid"), (980, 360)),
        ("11_switches",
         P.switch_cost_chart(bt.switches,
                             title="Market return in the 20 trading days after each switch"),
         (1500, 370)),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="build/charts")
    args = parser.parse_args()

    out_dir = C.ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = build_figures()
    for name, fig, (width, height) in figures:
        fig.update_layout(width=width, height=height)
        path = out_dir / f"{name}.html"
        fig.write_html(path, include_plotlyjs=PLOTLY_JS, full_html=True)
        print(f"  {path.relative_to(C.ROOT)}  ({width}x{height})")
    print(f"\n{len(figures)} figures written to {out_dir.relative_to(C.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
