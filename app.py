"""S&P 500 State Explorer — entry page.

Run locally with `make app`. The app reads only `data/processed/`; it never
downloads data or fits a model (CLAUDE.md §2).
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from src import config as C
from src import appdata as A
from src import ui

ui.page_setup("Overview")

st.title("The state of the US stock market, 1933-today")
st.markdown(
    """
This is a tool for asking one narrow question carefully:

> **Given only what was knowable at the time, how turbulent is the market, is its
> underlying drift positive or negative — and what has historically followed from
> each combination of the two?**

Two axes, each built only from past data:

- **Trend** — the probability that the market's current drift is above zero,
  from a filter that updates each day and remembers about *N* months back.
- **Volatility** — how turbulent today is *relative to its own history up to
  today*, from a GARCH model refitted each year on data available then.

Cross them and you get four states. Every number in this report is conditional
on a state, is shown next to the unconditional base rate, and carries an
uncertainty interval — because the honest sample size here is not twenty-four
thousand days, it is a few dozen drawdown episodes.
"""
)

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls()
core = A.compute_core(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct
)
frame = core.frame
manifest = A.load_manifest()

# ---------------------------------------------------------------- today
latest = frame.index[frame["state"].notna()].max()
row = frame.loc[latest]
state = row["state"]

st.markdown("### Where things stand")
cols = st.columns(5)
cols[0].metric("As of", f"{latest:%d %b %Y}")
cols[1].metric(
    "State",
    C.STATE_LABELS.get(state, "—"),
    help="Trend up/down at P(drift>0) = 0.5; turbulent above the chosen percentile.",
)
cols[2].metric("P(drift > 0)", f"{row['p_up']:.2f}",
               delta=f"drift {row['beta_ann']:+.1f}% p.a.", delta_color="off")
cols[3].metric("Volatility", f"{row['sigma_ann']:.1f}% p.a.",
               delta=f"{row['vol_pct'] * 100:.0f}th percentile", delta_color="off")

table = A.compute_outcome_table(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.horizon_days, controls.crash_threshold_pct,
)
state_row = table[table["state"] == state]
base_row = table[table["state"] == "all days"]
if len(state_row) and len(base_row):
    rate = float(state_row["crash_rate"].iloc[0]) * 100.0
    base = float(base_row["crash_rate"].iloc[0]) * 100.0
    cols[4].metric(
        f"P(fall of {controls.crash_threshold_pct}%+ in {controls.horizon_label})",
        f"{rate:.0f}%",
        delta=f"base rate {base:.0f}%",
        delta_color="off",
        help="Historical frequency from this state, not a forecast.",
    )

    lo = float(state_row["crash_rate_lo"].iloc[0]) * 100.0
    hi = float(state_row["crash_rate_hi"].iloc[0]) * 100.0
    n_eps = int(state_row["n_episodes"].iloc[0])
    st.info(
        f"**The state today is {C.STATE_LABELS.get(state, state).lower()}.** "
        f"Historically, from this state, a fall of {controls.crash_threshold_pct}% "
        f"or more within {controls.horizon_label} happened on "
        f"**{rate:.0f}%** of days (90% interval {lo:.0f}–{hi:.0f}%), against an "
        f"unconditional **{base:.0f}%**. That rate rests on **{n_eps} distinct "
        f"drawdown episodes**. It describes the historical record from this state. "
        f"It is not a forecast, and it says nothing about when."
    )

st.markdown(
    """
### How to use this

| Page | What it answers |
|---|---|
| **Explorer** | Where has the market been in these terms? Panels 1-4: the price history shaded by state, the volatility and trend panels behind it, and the state map. |
| **What followed** | What happened next, from each state, over your chosen horizon — with base rates, intervals, and episode counts. Plus every drawdown of 20% or more since 1928 and the state the map was in when it began. |
| **Rule test** | One deliberately simple switching rule, fully costed, across the whole parameter grid. What it saved and what it gave up. |
| **Findings** | The short memo, written from the numbers on the other pages. |
| **Methods** | Equations, data sources, every modelling choice, and the limitations. |

Start on the **Explorer**. Change the controls in the sidebar on any page; everything
recomputes.
"""
)

with st.expander("What this tool deliberately does not do"):
    st.markdown(
        """
- **It does not forecast.** There is no estimate here of the date, size, or
  likelihood of any coming fall. Every number is a historical frequency
  conditional on a state.
- **It does not recommend trades.** The rule on the Rule test page exists to
  put a cost on acting mechanically on the state map. It is labelled
  illustrative and reported with its switching costs and its failures.
- **It does not search for a flattering setting.** The defaults were fixed in
  writing before any outcome was computed, and the Rule test page shows the
  whole parameter grid rather than its best cell. Where the states barely
  differ, or the rule loses, that is reported as the result.
- **It cannot overcome its sample.** A century of daily data contains only
  about a dozen falls of 20% or more. Everything conditional on crashes rests
  on that handful of episodes, and the report says so next to each number.
"""
    )

sample = manifest.get("sample", {})
st.caption(
    f"Sample: {sample.get('first_return', '?')} to {sample.get('last_return', '?')}, "
    f"{sample.get('n_days', 0):,} trading days, of which "
    f"{sample.get('n_days_after_burn_in', 0):,} are used in statistics "
    f"(the model burn-in through {sample.get('burn_in_end', '?')} is excluded). "
    f"Pre-1957 values are the S&P 90 / predecessor composite spliced by the data vendor."
)

ui.footer(controls)
