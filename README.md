# S&P 500 State Explorer — trend × volatility

An interactive report on the state of the US stock market since 1928, along two
axes built only from information available at the time:

- **Trend** — the probability that the market's underlying drift is above zero,
  from a Kalman filter that updates daily and remembers about *N* months back.
- **Volatility** — how turbulent today is relative to its *own* history up to
  today, from a GJR-GARCH model refitted each year-end on data available then.

Cross the two and you get four states. The report shows what historically
followed each one — always against the unconditional base rate, always with a
block-bootstrap interval, and always with the number of **distinct drawdown
episodes** the figure actually rests on.

It is an educational analysis of historical data, not investment advice, and it
forecasts nothing.

---

## Quick start

```bash
make venv     # create .venv and install pinned dependencies
make data     # download and cache raw series into data/raw/ (one time)
make model    # fit everything offline -> data/processed/ + manifest.json
make test     # the validation suite
make app      # run the app at http://localhost:8501
```

`make model` takes about a minute. If `make` is not installed (it is not in the
default NixOS profile), the targets are one-liners — see the `Makefile`.

**NixOS note.** manylinux wheels need `libstdc++` at runtime. The `Makefile`
puts nix-ld's library directory on `LD_LIBRARY_PATH` automatically when it
exists; running the scripts by hand needs it set too:

```bash
export LD_LIBRARY_PATH=/run/current-system/sw/share/nix-ld/lib
```

## How it is put together

```
app.py                 entry page: where things stand, how to use the report
pages/                 Explorer · What followed · Rule test · Findings · Methods
src/
  config.py            paths, declared settings, palette
  data.py              cached fetchers, loaders, the §3 data checks
  garch.py             GJR-GARCH(1,1)-t: walk-forward, full-sample, EWMA
  kalman.py            local-level drift filter with time-varying observation noise
  states.py            the four states and the continuous decile view
  outcomes.py          forward outcomes, episode attribution, block bootstrap
  episodes.py          drawdown episodes
  backtest.py          the illustrative rule and the parameter grid
  markov.py            2-state Markov switching cross-check
  plots.py             every figure, as a function returning a Plotly figure
  appdata.py           the app's cached data layer
  ui.py                sidebar controls, callouts, footer
scripts/
  fetch_data.py        `make data`
  build_model.py       `make model`
  fetch_fred_patient.sh  slow retry loop for a throttled connection
  render_charts.py     every figure to standalone HTML, for review or sharing
tests/                 the §5 validation suite
data/raw/              cached downloads (git-ignored)
data/processed/        committed: the deployed app reads these
```

**The app never downloads data and never fits a model.** The offline pipeline
writes `data/processed/`; the app loads those files and recomputes only the
cheap, control-dependent parts — the Kalman filter, state labels, outcome
tables, bootstrap intervals and the backtest. Both import the same functions
from `src/`, so there is one implementation of every computation.

## The validation suite

`make test` runs 378 checks in about 70 seconds; `make test-all` adds four slow
ones that redo the walk-forward GARCH refits over the full history.

| File | What it pins down |
|---|---|
| `test_no_lookahead.py` | Every causal series is identical when recomputed on truncated data. Includes a **negative control**: the smoothed (hindsight) drift must *fail* the same test, or the test proves nothing. |
| `test_synthetic.py` | On simulated data with known drift and known GARCH parameters, both are recovered; the filter's lag scales with *N*. |
| `test_data_checks.py` | The §3 data checks, including that a fabricated 40% day fails. |
| `test_consistency.py` | The app reproduces the pipeline's reference outputs exactly. |
| `test_known_history.py` | 1987/2008/2020 volatility spikes, the major drawdowns and their depths, Markov regimes in 2008 and in the quiet mid-1990s. |
| `test_base_rate.py` | The share-weighted conditional crash rates equal the unconditional rate, for every combination of the controls. |
| `test_app.py` | Every page loads, every control steps through all its values, re-renders stay inside the time budget. |

## Deploying

The app is a standard Streamlit app and `data/processed/` is committed, so
Community Cloud needs only the repository:

1. push this repository to GitHub;
2. on <https://share.streamlit.io>, create an app pointing at `app.py`;
3. it installs from `requirements.txt` (use `requirements-lock.txt` to pin the
   full transitive set);
4. restrict viewer access to invited emails in the app's settings if it should
   stay private.

Nothing private is in the repository: `config/decisions.yaml` is git-ignored and
`data/raw/` is not committed.

## Current data caveats

Two series could not be downloaded when this build was made, because FRED
rate-limited and then blocked the build machine's IP. Both have documented
fallbacks, both are recorded in `data/processed/manifest.json`, and both are
surfaced in the app:

- **Cash return** uses Yahoo `^IRX` (13-week bill, 1960+) with zero before,
  instead of FRED `DTB3`/`TB3MS` (1934+). This understates what cash earned in
  1934-1959 and therefore understates the rule's return in the backtest.
- **Recession shading** uses the NBER's published peak/trough dates hardcoded in
  `src/data.py` instead of FRED `USREC`. Same information, primary source.

To replace both with the specified series once FRED is reachable:

```bash
bash scripts/fetch_fred_patient.sh    # or: make data
make model
```

The warnings disappear from the manifest and the app automatically.

## Enabling panel 8 ("Your decisions on the map")

Deferred in this build — the collaborator's dated trades were not available. The
switch is plumbed: set `report.show_decisions_page: true` in
`config/settings.yaml` (or `SHOW_DECISIONS_PAGE=1` in the environment) and add a
git-ignored `config/decisions.yaml`:

```yaml
decisions:
  - {date: 2024-05-14, ticker: MSFT,  action: sell,             note: "sold near annual high"}
  - {date: 2024-06-03, ticker: IBM,   action: sell,             note: "sold near annual high"}
  - {date: 2024-07-01, ticker: ^GSPC, action: reduce_equities,  note: "moved largely out of equities"}
```

The page itself still needs building (`pages/6_Your_decisions.py`); `src/plots.py`
already accepts a decision overlay on the state map via `state_map(overlay=...)`.
Never commit real trade dates — the deployed app reads a public repository.

## Reading the report

Start on the **Explorer**, then **What followed**. Every chart carries a "How to
read this" note and a "What this does not show" note. The **Findings** memo is
written from the computed numbers and updates with them. **Methods** has the
equations, the sources, every modelling choice and the limitations.

`DECISIONS.md` logs every nontrivial choice made while building this, including
the ones that turned out to be wrong.
