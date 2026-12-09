"""Panel 10: methods, data sources, every modelling choice, and the limits."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src import appdata as A
from src import config as C
from src import ui

ui.page_setup("Methods")

if not A.data_is_built():
    ui.missing_data_stop()

controls = ui.sidebar_controls(show=("trend", "vol", "source"))
manifest = A.load_manifest()

st.title("Methods and caveats")
st.caption(
    "Everything needed to check or rebuild the numbers. Notation: "
    "P_t is the closing level, r_t = 100·ln(P_t / P_{t-1}) is the daily log "
    "return in percent."
)

# ---------------------------------------------------------------- 1. data
st.markdown("## 1 · Data")
retrieved = manifest.get("data_retrieved", {})
sources = manifest.get("sources", {})
rows = [
    {"Series": "S&P 500 daily OHLC, 1928-", "Source": "Yahoo Finance `^GSPC`",
     "Use": "the core series: every state, outcome and backtest",
     "Retrieved": retrieved.get("^GSPC", "—")},
    {"Series": "S&P 500 total return, 1988-", "Source": "Yahoo Finance `^SP500TR`",
     "Use": "cross-check of the price-vs-total-return effect",
     "Retrieved": retrieved.get("^SP500TR", "—")},
    {"Series": "Shiller monthly data, 1871-", "Source": "`ie_data.xls`, shillerdata.com",
     "Use": "long-horizon context", "Retrieved": retrieved.get("Shiller ie_data.xls", "—")},
    {"Series": "3-month T-bill", "Source": sources.get("cash_return", "—"),
     "Use": "cash return in the rule backtest",
     "Retrieved": retrieved.get("FRED DTB3", "—")},
    {"Series": "NBER recessions", "Source": sources.get("recession_flag", "—"),
     "Use": "chart shading", "Retrieved": retrieved.get("FRED USREC", "—")},
]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

sample = manifest.get("sample", {})
st.markdown(
    f"""
**Sample.** {sample.get('first_return', '?')} to {sample.get('last_return', '?')},
{sample.get('n_days', 0):,} trading days. The model burn-in through
**{sample.get('burn_in_end', '?')}** is greyed out in every chart and excluded
from every statistic, leaving {sample.get('n_days_after_burn_in', 0):,} days.

**Splicing.** Values before March 1957 are the S&P 90 and its predecessor
composites, spliced by the data vendor into one continuous `^GSPC` series. The
1920s and 1930s part of this history is therefore a different, narrower index
than the modern one, measured with less precision. Since the 1929-32 collapse is
by far the largest episode in the sample and much of the conditional evidence
leans on it, this matters: it is one reason the intervals on this page are wide
and the episode counts are printed next to every rate.

**Dividends.** `^GSPC` closes are price-index levels, so dividends are excluded
throughout. Both the rule and buy-and-hold are computed the same way, which keeps
the comparison internally consistent while understating the level of both.

**Checks run on every build** (`src/data.py`, mirrored in `tests/`): no duplicate
dates; dates monotone; all closes positive and finite; any daily move beyond 15%
flagged against a list of days known to be real (October 1987, October 2008,
March 2020, the 1929-33 stretch); any gap longer than five business days flagged
against a list of real closures (the March 1933 bank holiday, 11-14 September
2001).
"""
)

# ----------------------------------------------------------- 2. volatility
st.markdown("## 2 · Volatility")
st.markdown(
    r"""
**Model.** GJR-GARCH(1,1) with Student-*t* errors and a constant mean:

$$\sigma_t^2 = \omega + \bigl(\alpha + \gamma \cdot \mathbb{1}[r_{t-1} < 0]\bigr) r_{t-1}^2 + \beta\,\sigma_{t-1}^2$$

The $\gamma$ term is the leverage effect: a fall of a given size raises
tomorrow's expected volatility more than a rise of the same size. Student-*t*
errors rather than normal because daily equity returns have far fatter tails than
a normal allows, and a normal likelihood would mistake those tails for
volatility.

**Walk-forward is the default.** Parameters are re-estimated at each year-end on
an expanding window, with a minimum of five full years, and those fixed
parameters filter $\sigma_t$ through the following calendar year. Day *t* is
therefore filtered with parameters estimated on data ending before *t*'s year
began, and the recursion itself uses only $r_{t-1}$ and $\sigma_{t-1}$.

**Why the filter is implemented here rather than taken from `arch`.** The
recursion above is causal, but the convenience paths in the `arch` package
initialise it from a backcast computed over whichever array they are handed —
feeding in the full history would leak end-of-sample information into the early
observations. So `arch` is used for one thing only, maximum-likelihood estimation
on a window, and the forward filter is run explicitly from a stated initial
condition: the unconditional variance implied by the first fit. Its influence
decays geometrically with $\beta \approx 0.91$ and is negligible long before
burn-in ends.

**The one place look-ahead exists.** Days inside the *first* fit window have to
be filtered with the first parameter set, which was estimated on those same days.
That is exactly why the burn-in period is excluded from every statistic rather
than merely annotated.

**Alternatives in the sidebar.** *Full-sample* fits one parameter set on all
history — a mild look-ahead, offered for comparison and labelled as such.
*EWMA(λ=0.94)* has no fitted parameters at all: $\sigma_t^2 = \lambda
\sigma_{t-1}^2 + (1-\lambda) r_{t-1}^2$, initialised at $r_0^2$, fully causal.

**Trailing percentile.** Turbulence is always relative: the percentile of
$\sigma_t$ within $\sigma_1 \ldots \sigma_t$ only, an expanding window, never
the full sample. A day in 1995 is compared with 1928-1995, not with 2020.
Percentiles are suppressed until
{min_obs} observations exist, which falls inside burn-in.
""".replace("{min_obs}", str(C.settings()["model"]["min_obs_for_percentile"]))
)

params = A.load_garch_params()
with st.expander("Fitted GARCH parameters"):
    fs = params[params["kind"] == "full-sample"]
    wf = params[params["kind"] == "walk-forward"]
    if len(fs):
        r = fs.iloc[0]
        st.markdown(
            f"**Full-sample fit** ({int(r['n_obs']):,} observations): "
            f"ω={r['omega']:.4f}, α={r['alpha']:.4f}, γ={r['gamma']:.4f}, "
            f"β={r['beta']:.4f}, ν={r['nu']:.2f}. "
            f"Persistence α+γ/2+β = {r['alpha'] + r['gamma'] / 2 + r['beta']:.4f}. "
            f"γ is {r['gamma'] / r['alpha']:.1f}× α, so a down-move moves "
            f"tomorrow's variance far more than an up-move of the same size."
        )
    st.markdown(
        f"**Walk-forward fits:** {len(wf)} annual re-estimations, "
        f"{int(wf['converged'].sum())} of which converged. The spread below "
        f"shows how much the parameters themselves moved over the century."
    )
    show = wf[["fit_end", "n_obs", "omega", "alpha", "gamma", "beta", "nu"]].copy()
    show["fit_end"] = pd.to_datetime(show["fit_end"]).dt.strftime("%Y-%m-%d")
    st.dataframe(show, hide_index=True, width="stretch", height=260)

# ---------------------------------------------------------------- 3. trend
st.markdown("## 3 · Trend")
st.markdown(
    r"""
**Model.** A local-level (random-walk) state-space model for the drift, with the
volatility model supplying a time-varying observation variance:

$$r_t = \beta_t + \sigma_t e_t, \quad e_t \sim N(0,1); \qquad
\beta_t = \beta_{t-1} + \eta_t, \quad \eta_t \sim N(0, q)$$

Filtered with $R_t = \sigma_t^2$ from section 2:

$$P \leftarrow P + q; \qquad K = \frac{P}{P + \sigma_t^2}; \qquad
b \leftarrow b + K (r_t - b); \qquad P \leftarrow (1-K) P$$

Outputs: $\hat\beta_t$ (also annualised ×252), $sd_t = \sqrt{P_t}$,
$z_t = \hat\beta_t / sd_t$, and $P(\beta_t > 0) = \Phi(z_t)$. Initialised at
$b=0$, $P=1$, which is diffuse relative to a daily drift of order 0.03% and is
covered by burn-in.

**Why filter the drift of returns, and not the level of log price.** The
tempting move is to run a local-level model on log price and call the smoothed
line "the trend". For an index that is close to a random walk, this does nothing
useful: the likelihood drives the estimated observation variance towards zero,
the filter sets its gain to nearly one, and the "denoised" log price is the log
price back again. Nothing has been learned, but the output looks authoritative.
The quantity that genuinely is hidden, slow-moving and worth estimating is the
*drift*; and we do not have to estimate the observation noise, because the GARCH
model already measures it.

**Mapping the control to $q$.** $q = \bar\sigma_t^2 / N^2$, where $\bar\sigma_t$
is the *trailing* (expanding) median of $\sigma$ and $N$ is the trend memory in
trading days. In steady state the local-level gain solves
$K^2\sigma^2 + qK - q = 0$, so for $q \ll \sigma^2$,
$K \approx \sqrt{q}/\sigma = \bar\sigma/(N\sigma) \approx 1/N$ when volatility
is near its typical level. A gain of $1/N$ means an exponential memory of about
$N$ days — which is what the control promises. Using the trailing rather than
the full-sample median keeps the mapping causal.

**Filtered only.** Every state label, outcome table and backtest position uses
the filtered (causal) estimate. A smoothed (Rauch-Tung-Striebel) version exists
in the code for illustration, is labelled "uses future data, hindsight only",
and feeds nothing.
"""
)

# --------------------------------------------------------------- 4. states
st.markdown("## 4 · States, and the Markov cross-check")
st.markdown(
    f"""
**The four states.** Trend up when $P(\\beta_t > 0) \\ge 0.5$, down otherwise.
Turbulent when the trailing volatility percentile is at or above the threshold
control (default the 80th), calm otherwise. The continuous decile view on the
Explorer page exists so that the hard cuts cannot hide a smooth gradient.

**Independent cross-check.** A two-state Hamilton Markov-switching model with a
switching mean *and* switching variance, fitted to **weekly** log returns
({manifest.get('markov', {}).get('n_weeks', 0):,} weeks). This is a different
model family answering the same question — it finds its own two regimes from the
data instead of being told where to cut a percentile. A walk-forward version is
refit each year-end and filtered forward with fixed parameters; the full-sample
version is descriptive only and is labelled so wherever it appears.
"""
)

agreement = A.compute_markov_agreement(
    controls.vol_source, controls.vol_threshold_pct, which="p_high_vol_wf"
)
if agreement is None:
    agreement = A.compute_markov_agreement(
        controls.vol_source, controls.vol_threshold_pct, which="p_high_vol_fs"
    )
if agreement is not None:
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(agreement, width="stretch")
    with right:
        st.markdown(
            f"""
The two methods agree on **{agreement.attrs['agreement'] * 100:.1f}%** of the
{agreement.attrs['n']:,} classified days at the current threshold. They
disagree in both directions, which is the useful part: the Markov model carries
regimes for weeks after a shock, while the percentile label can flip back within
days. Neither is "right"; the agreement rate is here so you can judge how much
of the state map is an artefact of one volatility model.
"""
        )

# ------------------------------------------------------------- 5. outcomes
st.markdown("## 5 · Forward outcomes and uncertainty")
boot = manifest.get("bootstrap", {})
st.markdown(
    f"""
For each day *t* and horizon *h* trading days:

- **forward return** $\\ln(P_{{t+h}}/P_t)$, reported as a simple percentage
  total return (a monotone transform, so medians and percentiles carry over);
- **forward maximum drawdown** $\\min_{{s \\in (t,\\,t+h]}} (P_s/P_t - 1)$,
  reported as a positive depth;
- **crash indicator**: the forward maximum drawdown at or beyond the threshold.

Days whose window would run past the end of the data are **excluded, never
truncated**, so no horizon is quietly shortened at the end of the sample.

**Why the intervals are wide.** Two reasons, both real:

1. *Overlapping windows.* Two consecutive days share all but one day of their
   forward window. Twenty-three thousand daily observations behave like a far
   smaller number of independent ones. Intervals therefore come from a
   stationary (Politis-Romano) block bootstrap with mean block length
   max(*h*, {boot.get('min_mean_block', 63)}) trading days, applied to the
   *joint* series of state labels and outcomes, so both the dependence between
   neighbouring days and the link between a day's state and its own outcome
   survive the resampling. {boot.get('n_boot', '?')} resamples, seed
   {boot.get('seed', '?')}, {int(float(boot.get('ci', 0.9)) * 100)}% intervals.
2. *Few independent episodes.* There are about a dozen falls of 20% or more in
   this entire sample. Divided among four states, some cells rest on two or
   three. The count of **distinct episodes** is printed next to every rate, and
   cells below {C.settings()['report']['min_episodes_flag']} are flagged, because
   that count — not the day count — is the sample size.

**Base-rate integrity.** The share-weighted average of the four conditional
crash rates must equal the unconditional rate exactly, by the law of total
probability. This is asserted in the test suite for every combination of the
controls; the current build records
{manifest.get('base_rate_identity', {}).get('weighted', float('nan')):.6f} against
{manifest.get('base_rate_identity', {}).get('unconditional', float('nan')):.6f}.

**Drawdown episodes.** Peak-to-trough on closing prices: an episode runs from a
running-maximum close to the lowest close before the index first closes back at
or above that peak. Depths are therefore close-to-close and slightly shallower
than headline intraday figures.
"""
)

# ------------------------------------------------------------- 6. backtest
st.markdown("## 6 · The rule backtest")
st.markdown(
    f"""
Signal at the close of *t*; position changes at the close of *t+1*; the new
position earns the return from *t+1* to *t+2*. Costs are charged on the whole
position at each change, at the sidebar's basis-point setting. Cash earns the
3-month T-bill yield, converted as *y*/100/252. Both legs use the price index.

The reported metrics are CAGR, annualised volatility, maximum drawdown, worst
12-month return, share of time out of the market, number of switches, and the
average market return over the 20 trading days after each exit and each
re-entry. The last two are the whipsaw ledger, and the full
{len(C.control('trend_memory')['options'])}×{len(C.control('vol_threshold_pct')['options'])}
parameter grid is always shown.
"""
)

# ----------------------------------------------------------- 7. limitations
st.markdown("## 7 · What this analysis cannot say")
st.markdown(
    """
1. **Nothing about timing.** Every figure is a historical frequency conditional
   on a state. "15% of days in this state were followed by a 20% fall within six
   months" is not "there is a 15% chance of a fall in the next six months", and
   it contains no information about *when* inside the horizon.
2. **Nothing about cause.** Volatility and drift are descriptions of the price
   series. The map cannot distinguish a fall caused by rates from one caused by
   earnings, and would not have seen either coming.
3. **One market, one history.** Ninety-odd years of one index, with about a
   dozen major drawdowns, three of which (1929-32, 1973-74, 2007-09) dominate
   every conditional statistic. The intervals describe sampling noise within
   that history; they cannot describe the chance that the next episode does not
   resemble any of them.
4. **The map lags by construction.** It is causal, so it turns after the market
   does. In October 1987 the trend leg still read P(drift>0) ≈ 0.69 the day
   after the crash. Treating a turn in the map as an early warning is a
   misreading of what it is.
5. **Thresholds are conventions.** 0.5 on the trend leg and a percentile on the
   volatility leg are choices, not discoveries. The sidebar moves them, and the
   decile heatmap and robustness grid exist so that the sensitivity is visible
   rather than assumed away.
6. **Survivorship and splicing.** The index is reconstituted continuously and
   the pre-1957 history is a different, narrower index. Both make the early
   sample less comparable with the late one than a single line suggests.
"""
)

# ------------------------------------------------------------ 8. provenance
st.markdown("## 8 · Provenance and reproduction")
st.markdown(
    f"""
```
make data    # cache raw series (never overwrites a cached retrieval)
make model   # fit everything, write data/processed/ + manifest.json
make test    # the validation suite
make app     # run this app
```

The app loads `data/processed/` and recomputes only the Kalman filter, state
labels, outcome tables, bootstrap intervals and the backtest. It never downloads
data and never fits a model. Both the pipeline and the app import the same
functions from `src/`, so there is one implementation of every computation.

Built **{manifest.get('built_at', '?')}** in {manifest.get('build_seconds', '?')}s ·
commit `{manifest.get('git_commit', '?')}`
"""
)
with st.expander("Full manifest"):
    st.code(json.dumps(manifest, indent=2), language="json")

with st.expander("Validation suite (CLAUDE.md §5)"):
    st.markdown(
        """
| Test | What it asserts |
|---|---|
| **No look-ahead** | For a set of cut dates *T*, every causal series recomputed on data truncated at *T* matches the full run exactly for days up to *T* — the walk-forward σ, the trailing percentile, the Kalman outputs, state labels and backtest positions. Also asserts directly that every GARCH fit window ends before the first day it is applied to. |
| **Synthetic recovery** | On simulated data with a known piecewise drift and known GARCH parameters, the filter tracks the drift with roughly the lag each *N* implies, and the GARCH fit recovers the parameters approximately. |
| **App/pipeline consistency** | The app's live computations reproduce the pipeline's reference outputs at the default settings, bit for bit. |
| **Known history** | σ spikes in October 1987, October 2008 and March 2020; 1929-32, 1973-74, 2000-02, 2007-09 and 2020 all appear as ≥20% drawdowns with plausible depths; the Markov regime is turbulent in late 2008. |
| **Base-rate integrity** | The share-weighted average of conditional crash rates equals the unconditional rate, for every combination of the controls. |
| **App smoke test** | Every page loads and every control steps through all its values without an exception, within the render-time target. |
"""
    )

ui.footer(controls)
