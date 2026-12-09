"""Panels 1-4: overview chart, volatility, trend, state map."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import appdata as A
from src import config as C
from src import data as D
from src import plots as P
from src import ui

ui.page_setup("Explorer")

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls()
core = A.compute_core(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct
)
frame = core.frame

st.title("Explorer")
st.caption(
    f"Trend memory {controls.trend_memory_label} · turbulent above the "
    f"{controls.vol_threshold_pct}th percentile · {controls.vol_source_label}"
)

# --------------------------------------------------------------- date range
full_lo, full_hi = frame.index[0].date(), frame.index[-1].date()
lo, hi = st.select_slider(
    "Date range",
    options=list(frame.index.year.unique()),
    value=(int(frame.index[0].year), int(frame.index[-1].year)),
    help="Narrows every panel on this page. The models themselves always use "
         "the full history; this only changes what is drawn.",
)
view = frame.loc[str(lo): str(hi) + "-12-31"]
if view.empty:
    st.warning("No data in that range.")
    st.stop()

# ------------------------------------------------------------ panel 1
st.markdown("## 1 · The market, shaded by state")
spans = [
    (a, b) for a, b in D.recession_spans(frame["usrec"])
    if b >= view.index[0] and a <= view.index[-1]
] if frame["usrec"].any() else []

st.plotly_chart(
    P.overview_chart(
        view, recessions=spans,
        burn_in_end=core.burn_in_end if core.burn_in_end >= view.index[0] else None,
    ),
    width="stretch",
    config={"displaylogo": False},
)
ui.how_to_read(
    "The black line is the S&P 500 price index on a log scale, so equal vertical "
    "distances are equal percentage moves. The background colour and the ribbon "
    "underneath give the state on each day; grey vertical bands are NBER "
    "recessions, and the grey block at the left is model burn-in, excluded from "
    "every statistic. Hover anywhere for that day's drift, volatility and state.",
    "Which state comes next, or how long the current one lasts. The state is a "
    "description of the day it is drawn on, computed from data up to that day — "
    "not a signal about the following one. Dividends are excluded from the index.",
)

shares = view["state"].value_counts(normalize=True).reindex(C.STATE_ORDER).fillna(0)
cols = st.columns(4)
for col, name in zip(cols, C.STATE_ORDER):
    col.metric(C.STATE_LABELS[name], f"{shares[name] * 100:.0f}%",
               help=f"share of classified days in {lo}-{hi}")

# ------------------------------------------------------------ panel 2
st.markdown("## 2 · Volatility: how turbulent, relative to its own past")
markov_col = "p_high_vol_wf" if "p_high_vol_wf" in view else "p_high_vol_fs"
plot_frame = view.copy()
if markov_col in plot_frame:
    plot_frame["p_high_vol"] = plot_frame[markov_col]
label = ("Markov P(turbulent regime), walk-forward"
         if markov_col == "p_high_vol_wf" else
         "Markov P(turbulent regime), full-sample — descriptive only")

st.plotly_chart(
    P.volatility_chart(
        plot_frame, controls.vol_threshold_pct,
        burn_in_end=core.burn_in_end if core.burn_in_end >= view.index[0] else None,
        markov_label=label,
    ),
    width="stretch",
    config={"displaylogo": False},
)
ui.how_to_read(
    "The top panel is the model's estimate of annualised volatility — roughly, "
    "the size of a typical daily move scaled up to a year. The bottom panel "
    "turns that into a rank: where today's volatility sits within everything "
    "seen up to today. The dashed line is your turbulence threshold. The dotted "
    "line is a completely different model (Markov regime switching on weekly "
    "returns) answering the same question, as a cross-check.",
    "A level of volatility you should find alarming. The percentile is "
    "deliberately relative: 1990s-quiet and 1930s-quiet are not the same number "
    "of percent, and the threshold adapts. Volatility also says nothing about "
    "direction — the 20 largest up-days and the 20 largest down-days are both "
    "in turbulent stretches.",
)

# ------------------------------------------------------------ panel 3
st.markdown("## 3 · Trend: is the drift positive, and how sure can we be?")
st.plotly_chart(
    P.trend_chart(
        view,
        burn_in_end=core.burn_in_end if core.burn_in_end >= view.index[0] else None,
    ),
    width="stretch",
    config={"displaylogo": False},
)
ui.how_to_read(
    "The top panel is the filtered drift, annualised, with a band of plus and "
    "minus two standard deviations around it — the filter's own statement of how "
    "little it knows. The band is wide because daily returns are mostly noise: "
    "that is the honest width, not a drawing choice. The bottom panel is the "
    "probability that the drift is above zero, which is what the trend leg of "
    "the state uses, with the 0.50 cut marked.",
    "A prediction. The filter is causal and therefore lags: in October 1987 it "
    "still read P(drift>0) near 0.69 the day after the crash, because six months "
    "of prior gains outweighed one day. A shorter memory N reacts faster and "
    "whipsaws more; that trade-off is the point of the control.",
)

# ------------------------------------------------------------ panel 4
st.markdown("## 4 · The state map")
left, right = st.columns([3, 2])
with left:
    latest = frame.index[frame["state"].notna()].max()
    st.plotly_chart(
        P.state_map(
            view["vol_pct"], view["p_up"], controls.vol_threshold_pct,
            current=(latest, float(frame.loc[latest, "vol_pct"]),
                     float(frame.loc[latest, "p_up"]))
            if latest in view.index else None,
        ),
        width="stretch",
        config={"displaylogo": False},
    )
with right:
    grid, counts = A.compute_continuous_grid(
        controls.vol_source, controls.trend_memory_days,
        controls.horizon_days, controls.crash_threshold_pct,
    )
    st.plotly_chart(
        P.continuous_heatmap(
            grid, counts,
            value_label=f"P(fall {controls.crash_threshold_pct}%+), %",
            title="The same space without the hard cuts",
        ),
        width="stretch",
        config={"displaylogo": False},
    )

ui.how_to_read(
    "Left: every day in the window placed by its volatility percentile (across) "
    "and its P(drift>0) (up), with darker cells holding more days. The dashed "
    "lines are the two cuts that define the four states, and the marker is today. "
    "Right: the same plane split into deciles, coloured by the share of days that "
    "were followed by a fall of your crash size — so you can see whether the hard "
    "cuts are hiding a smooth gradient or a real break.",
    "A causal mechanism. Days cluster in the bottom-left and top-left because "
    "volatility is usually unremarkable and drift is usually positive; that is "
    "the shape of the market, not evidence about the corners. Decile cells with "
    "fewer than 20 days are left blank rather than coloured from almost nothing.",
)

ui.footer(controls)
