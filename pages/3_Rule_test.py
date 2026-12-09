"""Panel 7: the illustrative rule backtest, clearly labelled as illustrative."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import appdata as A
from src import config as C
from src import plots as P
from src import ui

ui.page_setup("Rule test")

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls()

st.title("Rule test")
st.error(
    "**Illustrative only — not a strategy, and not a recommendation.** The point "
    "of this page is to put a price on acting mechanically on the state map: what "
    "a switching rule would have saved in drawdown, and what it would have cost "
    "in return, switches and missed rebounds. The whole parameter grid is shown "
    "at the bottom, because the result at any single setting is not evidence."
)

st.markdown(
    f"""
**The rule.** Hold the equity index unless **P(drift > 0) < 0.5 *and* volatility
is above its {controls.vol_threshold_pct}th trailing percentile** — in which
case hold 3-month T-bills. Both conditions must hold; either one alone keeps you
invested.

**The accounting.** The signal is computed at the close of day *t*; the position
changes at the close of day *t+1*; a position in force from that close earns the
return from *t+1* to *t+2*. There is no same-day execution anywhere. Each switch
costs {controls.cost_bps} basis points on the whole position. Both the rule and
buy-and-hold are computed on the **price index**, so dividends are excluded from
both; the total-return cross-check below shows what that omission is worth.
"""
)

bt = A.compute_backtest(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.cost_bps,
)
manifest = A.load_manifest()
cash_source = (manifest.get("sources") or {}).get("cash_return", "unknown")
if cash_source.startswith(("FALLBACK", "NONE")):
    st.warning(
        f"**Cash leg caveat.** The T-bill series used for the cash return is a "
        f"fallback: {cash_source} This understates what cash earned in the "
        f"missing years, and therefore understates the rule's return. Rerun "
        f"`make data` and `make model` once FRED is reachable to replace it."
    )
else:
    st.caption(f"Cash return source: {cash_source}.")

# ---------------------------------------------------------------- metrics
metrics = bt.metrics.copy()
fmt = {
    "CAGR %": "{:+.2f}%", "Volatility % p.a.": "{:.2f}%",
    "Max drawdown %": "{:.1f}%", "Worst 12-month return %": "{:.1f}%",
    "Total growth (x)": "{:,.1f}x", "% time out of market": "{:.1f}%",
    "Switches": "{:,.0f}",
    "Avg market return next 20d after exit %": "{:+.2f}%",
    "Avg market return next 20d after re-entry %": "{:+.2f}%",
}
shown = pd.DataFrame(index=metrics.columns)
for series in metrics.index:
    shown[series] = [
        fmt.get(col, "{:.2f}").format(metrics.loc[series, col])
        if np.isfinite(metrics.loc[series, col]) else "—"
        for col in metrics.columns
    ]
shown.index.name = ""
st.dataframe(shown, width="stretch")

start = bt.settings.get("start")
end = bt.settings.get("end")
st.caption(
    f"Sample {start:%d %b %Y} to {end:%d %b %Y} (model burn-in excluded). "
    "The last two rows are the whipsaw ledger: what the market did over the 20 "
    "trading days after each exit (money forgone if positive) and after each "
    "re-entry (money lost if negative)."
)

st.plotly_chart(
    P.equity_chart(bt.strat_equity, bt.bh_equity, bt.strat_drawdown, bt.bh_drawdown),
    width="stretch",
    config={"displaylogo": False},
)
ui.how_to_read(
    "Top: one unit invested at the start, on a log scale, so a constant slope is "
    "a constant compound rate and the gap between the lines is a ratio, not a "
    "number of dollars. Bottom: how far each was below its own previous high at "
    "each point — the part a conservative holder actually feels.",
    "Taxes, bid-ask spreads beyond the flat cost charged, the cost of being "
    "wrong in a way that forces a decision, or the fact that this rule was "
    "written after seeing the history it is tested on. Dividends are excluded "
    "from both lines.",
)

# ------------------------------------------------------- whipsaw detail
st.markdown("### What each switch cost")
switches = bt.switches
if len(switches):
    exits = switches[switches["direction"] == "exit"]
    entries = switches[switches["direction"] == "re-entry"]
    ui.stat_strip([
        ui.Stat("Switches", f"{len(switches):,}", "moves in or out"),
        ui.Stat("Exits", f"{len(exits):,}", f"and {len(entries):,} re-entries"),
        ui.Stat(
            "Market up after an exit",
            f"{(exits['market_next20_pct'] > 0).mean() * 100:.0f}%",
            "of exits, over the next 20 days",
            help="An exit followed by a rising market is the whipsaw cost.",
        ),
        ui.Stat(
            "Market down after a re-entry",
            f"{(entries['market_next20_pct'] < 0).mean() * 100:.0f}%",
            "of re-entries, over the next 20 days",
        ),
    ])
    st.plotly_chart(
        P.switch_cost_chart(switches, title="Market return in the 20 trading days after each switch"),
        width="stretch",
        config={"displaylogo": False},
    )
    ui.how_to_read(
        "Each marker is one switch, placed at its date, showing what the index "
        "did over the following month of trading. Circles are exits, diamonds "
        "are re-entries. Points well above zero after an exit are rebounds the "
        "rule sat out.",
        "Whether the switch was right overall — a month is not the holding "
        "period, and an exit that misses a 3% bounce and then a 25% fall was "
        "still worth making. Read it alongside the drawdown panel, not instead "
        "of it.",
    )
else:
    st.info("This setting never left the market, so there is nothing to show here.")

# ------------------------------------------------- total-return cross-check
tr = A.compute_total_return_comparison(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.cost_bps,
)
if tr is not None:
    with st.expander("Does excluding dividends change the comparison? (1988+ cross-check)"):
        st.dataframe(
            tr.assign(**{
                "CAGR %": tr["CAGR %"].map("{:+.2f}%".format),
                "Max drawdown %": tr["Max drawdown %"].map("{:.1f}%".format),
            }),
            hide_index=True, width="stretch",
        )
        st.caption(
            f"Same rule and the same signal, run from {tr.attrs['start']} "
            "on the price index and on the total-return index. Dividends lift both "
            "lines; what matters for this report is whether they change the *gap*."
        )

# ----------------------------------------------------- robustness grid
st.markdown("## The whole grid, not the best cell")
grid = A.compute_robustness_grid(controls.vol_source, controls.cost_bps)
memory_order = list(C.control("trend_memory")["options"].keys())

metric_choice = st.radio(
    "Metric",
    options=[
        "CAGR minus buy-and-hold (pp)",
        "Max drawdown saved (pp)",
        "% time out of market",
        "Switches",
    ],
    horizontal=True,
)
st.plotly_chart(
    P.robustness_heatmap(
        grid, metric_choice, memory_order,
        diverging=metric_choice.endswith("(pp)"),
        title=f"{metric_choice}, across every trend memory and volatility threshold",
    ),
    width="stretch",
    config={"displaylogo": False},
)

beat = int((grid["CAGR minus buy-and-hold (pp)"] > 0).sum())
saved = int((grid["Max drawdown saved (pp)"] > 0).sum())
st.markdown(
    f"""
Across all **{len(grid)}** settings in the grid, the rule beat buy-and-hold on
compound return in **{beat}** of them and reduced the worst drawdown in
**{saved}**. Read the surface, not the corner: if the result flips sign between
neighbouring cells, the apparent effect at any one cell is noise.
"""
)
ui.how_to_read(
    "Each cell is a full backtest at that trend memory (across) and volatility "
    "threshold (up). On the two difference metrics the colour scale is centred "
    "at zero with grey in the middle: blue is better than buy-and-hold, red is "
    "worse. Numbers are printed in every cell.",
    "Statistical significance. Twenty cells over one history of one market is "
    "twenty views of the same few episodes, not twenty experiments. The grid is "
    "here so no single number can be mistaken for a discovery.",
)

with st.expander("Full grid as a table"):
    st.dataframe(
        grid.drop(columns=["trend_memory_days"]).style.format(
            {c: "{:.2f}" for c in grid.columns if grid[c].dtype.kind == "f"}
        ),
        hide_index=True, width="stretch",
    )

ui.footer(controls)
