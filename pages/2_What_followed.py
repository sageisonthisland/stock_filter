"""Panels 5-6: what followed each state, and every major drawdown."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import appdata as A
from src import config as C
from src import plots as P
from src import ui

ui.page_setup("What followed")

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls()
table = A.compute_outcome_table(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.horizon_days, controls.crash_threshold_pct,
)
boot = table.attrs.get("bootstrap", {})

st.title("What followed each state")
st.caption(
    f"Horizon {controls.horizon_label} · crash = a fall of "
    f"{controls.crash_threshold_pct}% or more · trend memory "
    f"{controls.trend_memory_label} · turbulent above the "
    f"{controls.vol_threshold_pct}th percentile"
)

# ------------------------------------------------------------ panel 5
st.markdown("## 5 · The record, state by state")

ui.thin_cell_warning(table)

display = table.copy()
display["State"] = display["state"].map(lambda s: C.STATE_LABELS.get(s, "All days"))
display["Share of days"] = display["share"].map(lambda v: f"{v * 100:.0f}%")
display["Median return"] = display["ret_median_pct"].map(lambda v: f"{v:+.1f}%")
display["10th-90th pct return"] = [
    f"{lo:+.0f}% to {hi:+.0f}%"
    for lo, hi in zip(display["ret_p10_pct"], display["ret_p90_pct"])
]
display["Median worst fall"] = display["dd_median_pct"].map(lambda v: f"-{v:.1f}%")
display["90th pct worst fall"] = display["dd_p90_pct"].map(lambda v: f"-{v:.1f}%")
display[f"P(fall {controls.crash_threshold_pct}%+)"] = display["crash_rate"].map(
    lambda v: f"{v * 100:.1f}%"
)
display["90% interval"] = [
    f"{lo * 100:.1f}-{hi * 100:.1f}%"
    for lo, hi in zip(display["crash_rate_lo"], display["crash_rate_hi"])
]
display["Distinct episodes"] = [
    f"{n}" + ("  ⚠" if thin else "")
    for n, thin in zip(display["n_episodes"], display["thin"])
]
display["Days"] = display["n_days"].map(lambda v: f"{v:,}")

st.dataframe(
    display[[
        "State", "Share of days", "Days", "Median return", "10th-90th pct return",
        "Median worst fall", "90th pct worst fall",
        f"P(fall {controls.crash_threshold_pct}%+)", "90% interval",
        "Distinct episodes",
    ]],
    hide_index=True,
    width="stretch",
)
st.caption(
    "The last row is the unconditional base rate over the same days — every "
    "conditional figure above it should be read against that row, and the "
    "share-weighted average of the four conditional crash rates equals it "
    "exactly. ⚠ marks a cell resting on fewer than "
    f"{C.settings()['report']['min_episodes_flag']} distinct drawdown episodes. "
    f"Intervals are {int(boot.get('level', 0.9) * 100)}% stationary block "
    f"bootstrap, {boot.get('n_boot', '?')} resamples, mean block "
    f"{boot.get('mean_block', '?')} trading days, seed {boot.get('seed', '?')}."
)

left, right = st.columns(2)
with left:
    st.plotly_chart(
        P.crash_probability_chart(
            table, controls.crash_threshold_pct, controls.horizon_label,
            title=f"P(fall of {controls.crash_threshold_pct}%+ within "
                  f"{controls.horizon_label}) by state",
        ),
        width="stretch",
        config={"displaylogo": False},
    )
with right:
    st.plotly_chart(
        P.forward_return_chart(
            table, controls.horizon_label,
            title=f"Total return over the following {controls.horizon_label}",
        ),
        width="stretch",
        config={"displaylogo": False},
    )

ui.how_to_read(
    "Left: the share of days in each state that were followed, within the "
    "horizon, by a fall of at least your crash size. The whiskers are the 90% "
    "block-bootstrap interval; the dashed line is the base rate across all days. "
    "A credit analogue: these are default rates by rating grade, with the "
    "portfolio average marked. Right: the dot is the median return that "
    "followed, the bar spans the 10th to 90th percentile — eight days in ten "
    "landed inside it.",
    "Independence. Consecutive days share nearly all of their forward window, so "
    "the day counts are not sample sizes; the episode column is closer to one. "
    "Nor is this a conditional forecast — it is the frequency with which the "
    "past, from a given state, went on to do something. The intervals cover "
    "sampling noise, not the possibility that the future differs from 1933-2026.",
)

with st.expander("Why the day counts are not the sample size"):
    st.markdown(
        f"""
Take the **{C.STATE_LABELS['turbulent-down'].lower()}** row. It may show several
hundred crash days, which sounds like strong evidence. But a single episode —
say the slide from October 2007 to March 2009 — supplies a crash day for *every*
day in the months before the fall, because each of those days had a 20% drop
inside its forward window. One episode, hundreds of "observations."

That is why the table reports **distinct episodes**: the number of separate
peak-to-trough drawdowns that actually generated those crash days. Across the
whole sample there are only about a dozen falls of 20% or more since 1928. Split
four ways, some cells are down to two or three. The bootstrap intervals widen to
reflect that, which is why some of them are nearly as wide as the gap they are
meant to measure.
"""
    )

# ------------------------------------------------------------ panel 6
st.markdown("## 6 · Every major drawdown, and the state it began in")

episodes = A.compute_episodes(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    min_depth=0.10,
)
major = episodes[episodes["depth"] <= -0.20].copy()
minor = episodes[episodes["depth"] > -0.20].copy()


def _episode_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["Peak"] = frame["peak_date"].dt.strftime("%d %b %Y")
    out["Trough"] = frame["trough_date"].dt.strftime("%d %b %Y")
    out["Depth"] = frame["depth"].map(lambda v: f"{v * 100:.1f}%")
    out["Days to trough"] = frame["days_to_trough"].map(lambda v: f"{int(v):,}")
    out["Days to recover"] = [
        f"{int(v):,}" if rec else "not yet"
        for v, rec in zip(frame["days_to_recover"], frame["recovered"])
    ]
    out["State at the peak"] = [
        C.STATE_LABELS.get(s, "—") if s is not None else "—"
        for s in frame["state_at_peak"]
    ]
    out["State when it first hit -10%"] = [
        C.STATE_LABELS.get(s, "—") if s is not None else "—"
        for s in frame["state_at_cross"]
    ]
    out["Days peak to -10%"] = [
        f"{int(v):,}" if np.isfinite(v) else "—" for v in frame["days_peak_to_cross"]
    ]
    return out


st.dataframe(_episode_table(major), hide_index=True, width="stretch")

turned_before = int(
    sum(1 for s in major["state_at_peak"] if s in ("calm-down", "turbulent-down"))
)
turbulent_at_cross = int(
    sum(1 for s in major["state_at_cross"] if s in ("turbulent-up", "turbulent-down"))
)
down_at_cross = int(
    sum(1 for s in major["state_at_cross"] if s in ("calm-down", "turbulent-down"))
)
st.markdown(
    f"""
Of the **{len(major)}** falls of 20% or more in this sample:

- the trend leg already read **down at the peak** in **{turned_before}** of them —
  so in the rest, the map was calling the trend up on the day the high was made;
- by the time the market was down 10%, the trend read down in
  **{down_at_cross}** and the volatility leg read turbulent in
  **{turbulent_at_cross}**.

That is the honest answer to "did the map flag trouble before, at, or after the
start?": mostly **after the start and before the worst of it**. It is a
description of conditions, not an early-warning system.
"""
)

st.plotly_chart(
    P.drawdown_chart(
        major, A.load_daily()["close"],
        title="Drawdown from the prior all-time closing high",
    ),
    width="stretch",
    config={"displaylogo": False},
)
ui.how_to_read(
    "The shaded area is how far below its previous all-time closing high the "
    "index sat on each day — the experience of holding it. Markers are the "
    "troughs of the episodes in the table above.",
    "Intraday lows. Everything here is close-to-close, so depths run slightly "
    "shallower than the headline figures usually quoted for 1929 or March 2020. "
    "Recovery is also nominal and excludes dividends.",
)

with st.expander(f"Corrections of 10-20% ({len(minor)} of them)"):
    st.dataframe(_episode_table(minor), hide_index=True, width="stretch")

ui.footer(controls)
