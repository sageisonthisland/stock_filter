# CLAUDE.md — S&P 500 State Explorer (trend × volatility)

## 1. What this project is

Build an interactive Streamlit app that a non-programmer can open from a link to explore the
**state of the US stock market** over ~100 years along two axes:

- **Trend:** how confident are we, using only past data, that the market's drift is currently positive?
- **Volatility:** how turbulent is the market right now, relative to its own history up to that day?

…and to see, honestly and with uncertainty, **what historically followed each state** over different horizons.

### Audience
The report is for Sage's collaborator: a former credit analyst with many years of experience, very
conservative, comfortable with base rates, default probabilities, and loss distributions, not a programmer.
They recently moved largely out of equities on a hunch from looking at the data, and want to *understand
that hunch better*. Write for that person: plain language, credit-style framing where it helps
(e.g. "crash probability by state" is analogous to "default rate by rating grade"), no jargon without a
one-line explanation.

Sage (the person you're working with) has a math background and is studying for actuarial exams;
technical discussion with her can be at full depth.

### Goals (in priority order)
1. **Soundness.** Every number in the report must be computable from data available at the time it refers
   to (no look-ahead), must be shown next to its base rate, and must carry an uncertainty interval.
2. **Insight.** Make it easy to see how risk differs by state, how sensitive conclusions are to
   timescale choices, and where the collaborator's own decisions fall on the state map.
3. **Interactivity.** Let the reader change timescales and thresholds and see results update.

### Non-goals: do not drift into these
- Predicting the date, size, or likelihood of a specific upcoming crash. The report describes
  **historical risk conditional on state**, not forecasts.
- Trading recommendations. Any rule backtest is illustrative, labeled as such, and includes its costs.
- Optimizing parameters to make any result look good. (See §8.)

Include a short, plain disclaimer in the report: educational analysis, not investment advice.

---

## 2. Deliverable

**A Streamlit app** (`app.py`) that Sage can run locally and deploy so the collaborator can open it from a
link, with no installation on their side. Plotly charts via `st.plotly_chart`; use WebGL traces (`scattergl`)
for long daily series; downsample to weekly only for display where daily adds nothing, never for computation.

### App architecture
- **Offline pipeline** (`make model`) does the slow, fitted parts: data cleaning, walk-forward GARCH,
  Markov switching, drawdown episodes. It writes versioned Parquet files to `data/processed/`, plus a
  `manifest.json` (data retrieval dates, model fit dates, package versions, git commit).
- **The app** loads those files and recomputes the cheap parts live from the sidebar controls: the Kalman
  drift filter (given σ_t), state classification, forward-outcome tables, bootstrap intervals, and the
  illustrative backtest. Wrap every computation in `@st.cache_data`, keyed on the control values.
  Vectorize; use `numba` for the Kalman loop and the bootstrap if a pure-NumPy version is too slow.
  Target: any control change re-renders in < 2 s.
- **The app never fits models or downloads data at runtime.** All model code lives in `src/` and is imported
  by both the pipeline and the app, so there is one implementation of every computation.
- Show the manifest (data as of …, models fit on …) in the app footer and the Methods page.
- Use a multipage layout (`pages/`) or tabs: **Explorer** (panels 1–4), **What followed** (5–6),
  **Rule test** (7), **Your decisions** (8), **Findings** (9), **Methods** (10).
- **Sharing:** deploy to Streamlit Community Cloud from a GitHub repo, with viewer access restricted to
  invited emails if Sage wants it private (check current Community Cloud options for private apps). Also
  keep a one-command local run (`make app`). Optional extra: a "Download snapshot" button that exports the
  current views to a static HTML file for offline reading.

### Controls (sidebar)
| Control | Values | Default |
|---|---|---|
| Trend memory N (Kalman horizon) | 1, 3, 6, 12, 24 months (21/63/126/252/504 trading days); slider | 6 months |
| Volatility threshold for "turbulent" | trailing percentile 50/70/80/90 | 80th |
| Forward horizon h | 1, 3, 6, 12 months | 6 months |
| "Crash" threshold (forward max drawdown) | 10%, 20%, 30% | 20% |
| Date range | brush/zoom on the main chart | full history |
| Volatility source | GARCH (walk-forward) / GARCH (full-sample) / EWMA λ=0.94 | GARCH walk-forward |

### Panels (in this order)
1. **Overview chart.** Log-scale S&P 500, background shaded by state (4 colors), recession bars (NBER,
   FRED `USREC`). Hover shows date, price, drift z, P(drift>0), σ_t, vol percentile, state.
2. **Volatility panel.** Annualized σ_t, its trailing percentile, Markov-switching P(turbulent regime)
   as a cross-check line.
3. **Trend panel.** Filtered drift β̂_t (annualized) with ±2·sd band, and P(β_t>0).
4. **State map.** Scatter or density of (vol percentile, P(drift>0)) for all days, current day highlighted,
   optional overlay of the collaborator's decision dates (panel 8).
5. **What followed each state.** A table and small-multiples chart: for each of the 4 states, the share of
   days in that state, the distribution of forward h-month return (median, 10th/90th pct), forward max
   drawdown (median, 90th pct), and **P(crash within h | state)** with a 90% block-bootstrap interval,
   **next to the unconditional base rate**. Also show the **number of distinct crash episodes** contributing
   to each cell. If a cell rests on < 5 episodes, flag it visibly.
6. **Major drawdowns table.** Every ≥ 20% drawdown since 1928: peak date, trough date, depth, days
   to trough, days to recover, state at the peak, state when the drawdown first hit −10%. This answers
   "did the state map flag trouble before, at, or only after the start?"
7. **Illustrative rule backtest (clearly labeled).** E.g. hold equities unless (P(drift>0) < 0.5 AND
   turbulent), then hold T-bills. Show equity curve (log), drawdown curve, and a metrics table vs. buy-and-hold:
   CAGR, volatility, max drawdown, worst 12-month return, % time out of market, number of switches, and
   **average return in the 20 trading days after each exit and each re-entry** (to show the whipsaw/missed
   rebound cost). Plus a **robustness heatmap** of the rule's result across the whole grid of N × vol threshold,
   so the reader sees the surface, not a cherry-picked point.
8. **"Your decisions on the map" (optional, local-only).** A small table of user-entered dated decisions
   (see §6) plotted on the state map and overview chart, for the index and, where relevant, for the
   single stock in question (same methodology applied to that stock's own returns). Text explains what the
   historical record says about each state the decisions fell in.
9. **Findings.** A short plain-language memo (written after results exist, see §9), every claim tied to a
   number visible elsewhere in the report.
10. **Methods & caveats appendix.** Equations, data sources with retrieval dates, every modeling choice and why,
    known limitations.

Each chart gets a 1–2 sentence **"How to read this"** and a **"What this does not show"** note.

---

## 3. Data

Cache all raw downloads in `data/raw/` with retrieval date in the filename; never silently re-download
over a cached file. Record source URL and retrieval date in `data/SOURCES.md`.

| Series | Source | Use |
|---|---|---|
| S&P 500 daily close (+ high/low/open where available), from 1928 | Yahoo `^GSPC` via `yfinance` | core |
| S&P 500 total return daily, from 1988 | Yahoo `^SP500TR` | sanity check of price-vs-TR effect |
| Shiller monthly data (price, dividends, CPI, real TR), from 1871 | Shiller's online data page (`ie_data.xls`) | long-horizon cross-check |
| 3-month T-bill | FRED `DTB3` (daily, 1954+), `TB3MS` (monthly, 1934+) | cash return in backtest |
| NBER recession indicator | FRED `USREC` | chart shading |
| Moody's Baa and Aaa yields (monthly, 1919+) | FRED `BAA`, `AAA` | phase-2 credit axis |
| MSFT, IBM daily | Yahoo | panel 8 |

FRED CSVs are downloadable without an API key via `https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES`.

Data checks (write them as tests): no duplicate dates; monotone dates; flag and inspect any |daily return| > 15%
(Oct 1987 is real; anything else needs a look); flag gaps > 5 trading days (1933 bank holiday and
Sept 2001 closures are real). Pre-1957 values are the S&P 90 / predecessor index spliced by the data vendor;
note this in Methods.

---

## 4. Methods (specify exactly; don't improvise silently)

Notation: P_t = close, r_t = 100·ln(P_t / P_{t−1}) (daily log return, in percent; percent scaling keeps the
GARCH optimizer stable).

### 4.1 Volatility: GJR-GARCH(1,1), Student-t errors
σ_t² = ω + (α + γ·1[r_{t−1}<0])·r_{t−1}² + β·σ_{t−1}², constant mean.

- **Default is walk-forward:** refit at each year-end on an expanding window (minimum 5 years of data);
  use those fixed parameters to filter σ_t through the following year (`arch`: `model.fix(params)`).
  The first 5 years are burn-in: show them greyed out and exclude them from all statistics.
- Also compute the full-sample fit and EWMA (λ = 0.94) as alternatives selectable in the UI, and report in
  Methods how much results change. Full-sample parameters are a mild look-ahead; say so.
- **Vol percentile is trailing:** percentile of σ_t within σ_1..σ_t (expanding window), never full-sample.

### 4.2 Trend: Kalman filter on the drift of returns
r_t = β_t + σ_t·e_t, e_t ~ N(0,1);  β_t = β_{t−1} + η_t, η_t ~ N(0, q).

Local-level filter with time-varying observation variance R_t = σ_t² from 4.1:
```
predict:  P ← P + q
gain:     K = P / (P + σ_t²)
update:   b ← b + K·(r_t − b);  P ← (1 − K)·P
```
- q from the trend-memory control N (trading days): q = σ̄² / N², where σ̄ is the trailing median of σ_t
  (steady-state gain ≈ √q/σ ≈ 1/N). Document this mapping in Methods.
- Init b = 0, P = 1 (diffuse relative to daily drift); covered by burn-in.
- Outputs: β̂_t (also annualized ×252), sd_t = √P_t, z_t = β̂_t/sd_t, P(β_t>0) = Φ(z_t).
- Filtered only (causal). If a smoothed (RTS) version is shown anywhere, label it "uses future data,
  hindsight view only," and never use it in panels 5–8.
- Explain in Methods why we filter the drift of returns rather than log price: for a near-random-walk index,
  a local-level model on log price estimates almost zero observation noise, so "denoising" log price does nothing.

### 4.3 States
Trend up/down: P(β_t>0) ≥ 0.5 vs < 0.5. Volatility calm/turbulent: trailing percentile below/above the
threshold control. Four states: calm-up, turbulent-up, calm-down, turbulent-down. Also offer a continuous view
(heatmap binned by deciles of each axis) so the hard thresholds don't hide structure.

### 4.4 Cross-check: Markov switching
2-state Hamilton model with switching mean and variance on **weekly** log returns
(`statsmodels` `MarkovRegression(k_regimes=2, switching_variance=True)`). Show filtered P(high-vol regime).
Full-sample parameters → label as descriptive. If feasible, also a walk-forward version. Report agreement
with the GARCH/Kalman state classification (confusion table) in Methods.

### 4.5 Forward outcomes
For day t and horizon h (trading days):
- forward return: ln(P_{t+h}/P_t)
- forward max drawdown: min over s in (t, t+h] of (P_s/P_t − 1)
- crash indicator: forward max drawdown ≤ −threshold
- Days with t+h beyond the data end are excluded, never truncated.

**Uncertainty:** overlapping windows make daily observations heavily dependent. Use a stationary block
bootstrap (mean block length ≥ h, and ≥ 63 days) on the joint series (state labels + outcomes) for 90%
intervals. Also report the count of **distinct crash episodes** (cluster crash-indicator days into episodes
by the underlying drawdown) behind each cell. These counts are small (a few dozen at most since 1928); the
report must make that visible.

### 4.6 Drawdown episodes
Peak-to-trough episodes with depth ≥ 20% (also list 10–20% corrections in a collapsible table). Recovery =
first close back at the prior peak.

### 4.7 Illustrative rule backtest
- Signal computed at close t; position changes at close t+1 (no same-day execution).
- Cost: 10 bps per switch (make it a control: 0 / 10 / 25 bps).
- Cash earns T-bill yield (DTB3 from 1954, TB3MS interpolated 1934–1953, 0 before 1934; note it).
- Price-index returns (dividends omitted) for both the strategy and buy-and-hold, stated clearly; optionally
  a 1988+ comparison on ^SP500TR.
- Metrics as in panel 7, plus the full parameter-grid heatmap. Never report only the best cell.

---

## 5. Validation: required before the report is shared

Write these as automated tests (`pytest`) and keep them passing:

1. **No look-ahead.** For a sample of cut dates T, recompute all causal series using data truncated at T and
   assert values at t ≤ T are identical to the full run (bit-for-bit or within 1e-10). This covers GARCH
   walk-forward σ_t, vol percentile, Kalman outputs, states, and backtest positions.
2. **Synthetic recovery.** Simulate returns with known piecewise drift and GARCH volatility; check the Kalman
   filter tracks the drift with roughly the expected lag for each N, and GARCH recovers parameters
   approximately.
3. **App/pipeline consistency:** the app's live computations reproduce the pipeline's reference outputs for
   the default settings (same functions from `src/`, so this mainly catches caching or wiring bugs).
4. **Known-history sanity checks:** σ_t spikes in Oct 1987, Oct 2008, Mar 2020; 1929–32, 2000–02, 2007–09,
   2020 appear as ≥ 20% drawdowns with plausible depths; Markov regime is "turbulent" in late 2008.
5. **Base-rate integrity:** the state-weighted average of conditional crash rates equals the unconditional
   rate (law of total probability), for every control setting.
6. **App smoke test:** with `streamlit.testing.v1.AppTest`, load every page, step every control through its
   values, and assert no exceptions and that tables and charts update. Check that a control change re-renders
   within the time target.

---

## 6. Collaborator's decisions (panel 8)

These are a private person's trades: **never commit them to the repo** (the deployed app reads from a public
or semi-public GitHub repo). Support two input routes:
- **Locally:** `config/decisions.yaml` (git-ignored).
- **Deployed:** Streamlit secrets (`st.secrets["decisions"]`, set in the Community Cloud dashboard), or a
  file uploader / editable `st.data_editor` table on the page that keeps entries in session state only.

If no decisions are provided, the page explains what it does and offers the editor. Fill in with Sage;
the dates are not known yet:

```yaml
decisions:
  - {date: YYYY-MM-DD, ticker: MSFT, action: sell, note: "sold near annual high"}
  - {date: YYYY-MM-DD, ticker: IBM,  action: sell, note: "sold near annual high"}
  - {date: YYYY-MM-DD, ticker: ^GSPC, action: reduce_equities, note: "moved largely out of equities"}
```

A config switch (`SHOW_DECISIONS_PAGE`, default true locally, settable via secrets when deployed) hides the
page entirely.

Frame panel 8 neutrally: "Here is the state each decision fell in, and here is what has historically followed
that state." Two good calls are a tiny sample; say so plainly but respectfully. Also show what happened after
each decision date in the data (for the index and the stock), without editorializing.

---

## 7. Stack & layout

- Python 3.11+, `uv` with pinned versions: streamlit, pandas, numpy, scipy, arch, statsmodels, yfinance,
  plotly, pyarrow, pyyaml, numba (if needed), pytest. Also export a `requirements.txt` for Community Cloud.
- Layout:
  ```
  app.py  pages/  .streamlit/config.toml
  src/  (data.py, garch.py, kalman.py, states.py, outcomes.py, backtest.py, episodes.py, plots.py)
  data/raw/ (git-ignored)  data/processed/ (committed: the deployed app needs it)  config/  tests/
  DECISIONS.md  data/SOURCES.md
  ```
- `make data`, `make model`, `make app`, `make test`. The pipeline must be reproducible from cached raw data.
- Plotting functions live in `src/plots.py` and return figures, so the app pages stay thin and charts are testable.
- Keep the committed processed data small (Parquet, float32 where precision allows) so the deployed app
  loads quickly.
- Seed every random process (bootstrap) and record seeds.

---

## 8. Working agreements for Claude Code

- **Plan first, then check in with Sage** before writing large amounts of code: confirm the data pulls work
  and the default settings.
- **Fix defaults before looking at outcomes.** The defaults in §2 are declared in advance. Don't change them
  after seeing results; if a change seems warranted, log it in `DECISIONS.md` with the reason and show both versions.
- **Report negative and null results.** If states barely differ in forward outcomes, or the rule loses to
  buy-and-hold, that *is* the finding. Don't hunt for a setting that "works."
- **Multiple comparisons:** the grid has many cells. Don't highlight the most extreme cell as a discovery.
  The robustness heatmap is the honest view.
- Log every nontrivial modeling choice in `DECISIONS.md` (one line each: choice, alternatives, reason).
- Milestones to check in at: (1) data cached and validated; (2) σ_t and Kalman outputs + no-look-ahead test
  passing; (3) forward-outcome tables with intervals; (4) first app build, run locally; (5) findings draft.

---

## 9. Findings memo guidance

Write it last, from the computed numbers only. Aim for ~300–500 words. Cover:
- How much do crash rates and forward-return distributions differ across the four states, versus the base rate,
  and how wide are the intervals?
- How did the state map behave at the start of each major drawdown: before, at, or after?
- How sensitive are conclusions to N and the vol threshold?
- What did the illustrative rule gain (drawdown reduction) and give up (return, missed rebounds, switches)?
- What the analysis cannot say: timing, causes, and the small number of independent episodes.

Tone: measured and concrete, the way a good credit memo states a loss expectation with its confidence.
No predictions about the current market beyond "the current state is X; historically, from X, …".

---

## 10. Possible phase 2 (only after phase 1 ships and Sage asks)
- Credit axis: Baa–Aaa spread (monthly, 1919+) and/or Baa–10y; trailing percentile; third state dimension.
- Gilchrist–Zakrajšek excess bond premium (Federal Reserve, monthly 1973+).
- Valuation context: Shiller CAPE trailing percentile, shown as context, not as a state axis.
- Range-based volatility (Parkinson/Garman–Klass) where OHLC exists, compared with GARCH.
