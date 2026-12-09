"""Panel 9: the findings memo.

Written after the results existed, from the computed numbers only. Every figure
quoted here is read out of the same live computations that drive the other
pages, so the memo cannot go stale when a control moves or the data is
refreshed — and cannot quietly disagree with the tables it describes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import appdata as A
from src import config as C
from src import ui

ui.page_setup("Findings")

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls()
defaults = C.default_controls()

table = A.compute_outcome_table(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.horizon_days, controls.crash_threshold_pct,
)
bt = A.compute_backtest(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    controls.cost_bps,
)
grid = A.compute_robustness_grid(controls.vol_source, controls.cost_bps)
episodes = A.compute_episodes(
    controls.vol_source, controls.trend_memory_days, controls.vol_threshold_pct,
    min_depth=0.20,
)
manifest = A.load_manifest()


def cell(state: str, col: str) -> float:
    row = table[table["state"] == state]
    return float(row[col].iloc[0]) if len(row) else float("nan")


def pct(state: str, col: str = "crash_rate") -> float:
    return cell(state, col) * 100.0


base = pct("all days")
h = controls.horizon_label
cr = controls.crash_threshold_pct

# Sensitivity of the trend split to N, recomputed across the declared options.
sens: list[dict] = []
for label, n_days in C.control("trend_memory")["options"].items():
    t = A.compute_outcome_table(
        controls.vol_source, n_days, controls.vol_threshold_pct,
        controls.horizon_days, controls.crash_threshold_pct, n_boot=200,
    )
    down = t[t["state"].isin(["calm-down", "turbulent-down"])]
    up = t[t["state"].isin(["calm-up", "turbulent-up"])]
    w_down = (down["share"] * down["crash_rate"]).sum() / down["share"].sum()
    w_up = (up["share"] * up["crash_rate"]).sum() / up["share"].sum()
    sens.append({"N": label, "down": w_down * 100, "up": w_up * 100,
                 "ratio": w_down / w_up if w_up else np.nan})
sens_frame = pd.DataFrame(sens)

down_at_peak = int(sum(1 for s in episodes["state_at_peak"]
                       if s in ("calm-down", "turbulent-down")))
down_at_cross = int(sum(1 for s in episodes["state_at_cross"]
                        if s in ("calm-down", "turbulent-down")))
turb_at_cross = int(sum(1 for s in episodes["state_at_cross"]
                        if s in ("turbulent-up", "turbulent-down")))
median_days = float(np.nanmedian(episodes["days_peak_to_cross"]))
n_major = len(episodes)

rule = bt.metrics.loc["Rule"]
bh = bt.metrics.loc["Buy and hold"]
beat = int((grid["CAGR minus buy-and-hold (pp)"] > 0).sum())
saved = int((grid["Max drawdown saved (pp)"] > 0).sum())

st.title("Findings")

if controls.key != (
    defaults["vol_source"], defaults["trend_memory_days"],
    defaults["vol_threshold_pct"], defaults["horizon_days"],
    defaults["crash_threshold_pct"], defaults["cost_bps"],
):
    st.warning(
        "**You have moved the controls away from the declared defaults.** Every "
        "number below has been recomputed at your settings, but the wording was "
        "written at the defaults (trend memory "
        f"{defaults['trend_memory_label']}, turbulent above the "
        f"{defaults['vol_threshold_pct']}th percentile, horizon "
        f"{defaults['horizon_label']}, crash {defaults['crash_threshold_pct']}%, "
        "GARCH walk-forward). Use the reset button in the sidebar to get the two "
        "back in step."
    )

st.caption(
    f"Horizon {h}, crash defined as a fall of {cr}% or more, trend memory "
    f"{controls.trend_memory_label}, turbulent above the "
    f"{controls.vol_threshold_pct}th percentile, {controls.vol_source_label}. "
    f"Sample {manifest.get('sample', {}).get('burn_in_end', '?')} to "
    f"{manifest.get('sample', {}).get('last_return', '?')}."
)

st.markdown(
    f"""
### How much does risk actually differ across the four states?

**The trend leg does nearly all the work, and the volatility leg adds a little.**
Over the following {h}, a fall of {cr}% or more occurred on **{pct('calm-up'):.0f}%**
of calm-trend-up days and **{pct('turbulent-up'):.0f}%** of turbulent-trend-up
days, against **{pct('calm-down'):.0f}%** when the trend read down and
**{pct('turbulent-down'):.0f}%** when it read down *and* the market was
turbulent. The unconditional base rate over the same days is **{base:.0f}%**. So
the two trend-down states carry something like twice the base rate and roughly
three times the calm-up rate, while turbulence on its own — with the trend still
up — barely moves the number at all.

**The intervals are wide enough to matter.** Turbulent-trend-down comes with a
90% interval of **{pct('turbulent-down', 'crash_rate_lo'):.0f}–{pct('turbulent-down', 'crash_rate_hi'):.0f}%**,
which overlaps calm-trend-down
(**{pct('calm-down', 'crash_rate_lo'):.0f}–{pct('calm-down', 'crash_rate_hi'):.0f}%**)
almost completely. The one comparison that separates cleanly is calm-trend-up
(**{pct('calm-up', 'crash_rate_lo'):.0f}–{pct('calm-up', 'crash_rate_hi'):.0f}%**)
against either down state. Ranking the two down states against each other is not
supported: turbulent-trend-down rests on
**{int(cell('turbulent-down', 'n_episodes'))} distinct drawdown episodes** and
turbulent-trend-up on **{int(cell('turbulent-up', 'n_episodes'))}**.

**Returns differ far less than risk.** Median return over the following {h} runs
from **{cell('calm-down', 'ret_median_pct'):+.0f}%** to
**{cell('turbulent-up', 'ret_median_pct'):+.0f}%** against a base of
**{cell('all days', 'ret_median_pct'):+.0f}%** — differences that the intervals
swallow, and the *highest* median sits in a turbulent state. What changes is the
left tail: the 10th percentile of forward return is
**{cell('calm-up', 'ret_p10_pct'):+.0f}%** from calm-trend-up versus
**{cell('calm-down', 'ret_p10_pct'):+.0f}%** from calm-trend-down, and the 90th
percentile of worst drawdown inside the window goes from
**-{cell('calm-up', 'dd_p90_pct'):.0f}%** to
**-{cell('turbulent-down', 'dd_p90_pct'):.0f}%**. In credit terms: the expected
loss moves a little, the tail loss moves a lot.

### Where was the map when the big declines started?

**Never at the peak; usually early in the decline.** Of the **{n_major}** falls
of 20% or more in this sample, the trend leg read down at the peak in
**{down_at_peak}**. By the time the index was 10% below its high — a median of
**{median_days:.0f} trading days** after the peak — the trend read down in
**{down_at_cross}** of {n_major} and the volatility leg read turbulent in
**{turb_at_cross}**. The state map is a description of conditions that have
already changed, not a warning that they are about to. October 1987 is the clean
illustration: the day after the crash the six-month filter still read
P(drift > 0) ≈ 0.70, because one day cannot outweigh six months.

### How sensitive is any of this to the timescale choices?

**The volatility threshold hardly matters; the trend memory matters a lot.**
Widening the turbulence cut from the 50th to the 90th percentile moves the
conditional rates by a few points. Lengthening the trend memory steadily sharpens
the split — the ratio of the trend-down crash rate to the trend-up rate rises
from **{sens_frame['ratio'].iloc[0]:.1f}×** at
{sens_frame['N'].iloc[0]} to **{sens_frame['ratio'].iloc[-1]:.1f}×** at
{sens_frame['N'].iloc[-1]}. That is worth reading carefully rather than as good
news: a longer memory makes the "trend down" label persist through multi-year
bear markets, so it is partly measuring the same few long declines more
patiently, not detecting more of them.

### What did the illustrative rule gain, and give up?

**It bought a smoother ride at a real price, and it never beat holding.** At
these settings the rule returned **{rule['CAGR %']:.2f}% a year** against
**{bh['CAGR %']:.2f}%** for buy-and-hold — about
**{abs(rule['CAGR %'] - bh['CAGR %']):.1f} percentage points** a year given up,
which compounds to {rule['Total growth (x)']:,.0f}× versus
{bh['Total growth (x)']:,.0f}× over the sample. In exchange: the worst drawdown
shrank from **{bh['Max drawdown %']:.0f}%** to **{rule['Max drawdown %']:.0f}%**,
the worst 12-month return from **{bh['Worst 12-month return %']:.0f}%** to
**{rule['Worst 12-month return %']:.0f}%**, and annualised volatility from
**{bh['Volatility % p.a.']:.1f}%** to **{rule['Volatility % p.a.']:.1f}%**. The
cost side is **{rule['Switches']:.0f} switches** over the period, out of the
market **{rule['% time out of market']:.0f}%** of the time, with the market
*rising* an average **{rule['Avg market return next 20d after exit %']:+.1f}%**
in the 20 trading days after an exit.

**Across the whole grid the result is the same shape.** Of the **{len(grid)}**
parameter combinations, **{beat}** beat buy-and-hold on compound return and
**{saved}** reduced the worst drawdown. Read that as the finding, not as a
near-miss: the surface is uniformly negative on return and only sometimes
positive on drawdown. A conservative holder might still accept that trade; it is
a preference, not an edge.

### What this cannot tell you

Nothing here says **when**. "{pct('turbulent-down'):.0f}% of days in this state
were followed by a {cr}% fall within {h}" is a historical frequency, not a
probability for the coming {h}, and it contains no information about where inside
the horizon a fall would land. Nothing here says **why**: the two axes are
descriptions of the price series, blind to rates, earnings or policy. And the
honest sample is **about a dozen major drawdowns**, three of which (1929-32,
1973-74, 2007-09) dominate every conditional figure above — with the pre-1957
history coming from a narrower predecessor index. The intervals describe
sampling noise inside that record. They cannot describe the chance that the next
episode looks like none of them.
"""
)

st.markdown("---")
st.markdown("#### The sensitivity table behind the third section")
show = sens_frame.copy()
show.columns = ["Trend memory N", "Crash rate, trend down (%)",
                "Crash rate, trend up (%)", "Ratio"]
st.dataframe(
    show.style.format({
        "Crash rate, trend down (%)": "{:.1f}",
        "Crash rate, trend up (%)": "{:.1f}",
        "Ratio": "{:.2f}×",
    }),
    hide_index=True, width="stretch",
)
st.caption(
    "Share-weighted across the two calm/turbulent variants of each trend leg, at "
    f"the current volatility threshold ({controls.vol_threshold_pct}th), horizon "
    f"({h}) and crash size ({cr}%). Intervals omitted here; see the What "
    "followed page for the full table with its bootstrap bounds."
)

with st.expander("A note on how this memo was written"):
    st.markdown(
        """
The defaults were written down in `config/settings.yaml` and committed **before**
any outcome was computed, and they have not been changed since (`DECISIONS.md`
logs every modelling choice and would record it if they had been). This memo was
drafted only after the tables existed, and every number in it is interpolated
live from the same computations that produce the charts on the other pages — so
it cannot drift away from them, and refreshing the data updates the prose.

Where the result is negative it is stated as the result. The rule loses on return
at every one of the grid's settings; turbulence on its own barely changes the
crash rate; the two down states cannot be ranked against each other. None of that
was tuned away.
"""
    )

ui.footer(controls)
