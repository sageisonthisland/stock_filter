# Decisions log

One line per nontrivial choice: what was chosen, what the alternatives were,
and why (CLAUDE.md §8). Defaults declared in `config/settings.yaml` were fixed
**before** any outcome was computed and have not been changed since.

---

## Environment and tooling

| # | Choice | Alternatives | Why |
|---|---|---|---|
| E1 | `.venv` + pip with a pinned `requirements.txt`, plus `requirements-lock.txt` from `pip freeze` | `uv` (as CLAUDE.md §7 asks) | `uv` is not installed on this NixOS machine and is not in the system profile. Same pinning guarantee; `requirements.txt` is what Streamlit Community Cloud reads anyway. Switch to `uv` freely — the files are compatible. |
| E2 | `numba` not used | numba-jit the Kalman loop and the bootstrap | §7 says "if needed". It isn't: the Kalman loop over 24,851 days runs in 38 ms, the full 1,000-resample bootstrap in 0.65 s, and the whole 20-cell robustness grid in 0.9 s. Adding a compiler toolchain for that would be cost without benefit. |
| E3 | `Makefile` sets `LD_LIBRARY_PATH` to nix-ld's library directory when it exists | expect the user to set it; use nix-shell | manylinux wheels (numpy, pyarrow, scipy) need `libstdc++` at runtime, which NixOS does not put on the default loader path. The conditional is a no-op on ordinary Linux and macOS. |
| E4 | HTTP fetches try `requests` then fall back to the `curl` binary | `requests` only | On this sandboxed network urllib3 connections stall where `curl` succeeds. Raw downloads are a one-time cost and then cached, so the transport cannot affect reproducibility. |
| E5 | Charts render to HTML and are screenshotted with headless Firefox (`scripts/render_charts.py`) | `kaleido` static export | Plotly's `kaleido` v1 requires Chrome specifically; Firefox was already installed. No extra download. |
| E6 | `STOCK_FILTER_NO_WEBGL=1` swaps `Scattergl` for `Scatter` | WebGL always | §2 asks for WebGL traces on long daily series, which is right for 25,000 points. But a browser without WebGL renders a `Scattergl` trace as *nothing*, silently. The switch keeps the default fast and gives a working fallback. |

## Data

| # | Choice | Alternatives | Why |
|---|---|---|---|
| D1 | Raw files carry their retrieval date in the filename and are never overwritten | overwrite on refresh | A download is a dated historical record. Re-running `make data` must not silently change what a past build was based on. |
| D2 | **Cash return currently uses a fallback: Yahoo `^IRX` (13-week bill, 1960+), zero before** | FRED `DTB3` + `TB3MS` as §4.7 specifies | FRED blocked this machine's IP during the build (HTTP/2 stream resets, then silent timeouts; `scripts/fetch_fred_patient.sh` retried for over an hour). The fallback understates cash for 1934-1959 and therefore **understates the rule's return**. The manifest records it, the Rule test page shows a banner, and one `make data && make model` once FRED is reachable replaces it. |
| D3 | **Recession shading currently uses a fallback**: NBER published peak/trough dates hardcoded in `src/data.py` | FRED `USREC` | Same FRED block. `USREC` *is* this list expanded to a monthly indicator, so the shading is the same information from the primary source. Recorded in the manifest. |
| D4 | Shiller workbook taken from the shillerdata.com (wsimg) mirror rather than the Yale page | Yale `econ.yale.edu/~shiller/data/ie_data.xls` | The Yale copy stops at 2023-09; the wsimg copy reaches 2024-09. Both lag the present, which is fine for a long-horizon cross-check and is stated in `data/SOURCES.md` and on the Methods page. |
| D5 | `^GSPC` unadjusted close (price index, dividends excluded) is the core series | total-return index | Only `^SP500TR` has dividends and it starts in 1988. Using the price index throughout keeps one consistent series back to 1928; both the rule and buy-and-hold use it, so the comparison is internally consistent. The 1988+ `^SP500TR` cross-check on the Rule test page shows what the omission is worth. |
| D6 | Known-real extreme days and known-real market closures are allow-listed, not suppressed | hard-fail on any outlier; silently ignore | The checks must flag 19 October 1987 and the March 1933 bank holiday — and then pass, because they are real. The allow-list is in `src/data.py` and the flagged rows are still reported. |
| D7 | `^IRX` is fetched by `make data` as a standing fallback series | fetch only when FRED fails | It costs one small download and means the pipeline never silently drops to zero cash. |

## Volatility (§4.1)

| # | Choice | Alternatives | Why |
|---|---|---|---|
| V1 | The GJR variance recursion is implemented in `src/garch.py`; `arch` is used only for maximum-likelihood estimation | use `arch`'s `fix()`/`forecast()` end to end | `arch`'s convenience paths initialise the recursion from a backcast computed over the whole array handed to them, which would leak end-of-sample information into the early observations. Running the forward filter here makes causality explicit, auditable and testable, and makes the annual parameter switch trivial. |
| V2 | First fit window = the year-end completing 5 **full** calendar years (≥200 trading days each) | 5 years as a date offset from the first observation | The series starts 30 December 1927, so a date offset lands 2 days short of end-1932 and would have thrown away a whole extra year to burn-in. The full-calendar-year rule gives a first window of 1,252 observations ending 1932-12-30. |
| V3 | Variance recursion initialised at the unconditional variance implied by the first fit | sample variance of the first year; `arch`'s backcast | Deterministic, stated, and its influence decays geometrically (β ≈ 0.91), so it is long gone before burn-in ends. |
| V4 | Burn-in is **excluded** from every statistic, not merely annotated | grey it out but keep it in the tables | Days inside the first fit window are filtered with parameters estimated on those same days. That is genuine look-ahead, so the only honest treatment is to fence it off. `tests/test_no_lookahead.py` asserts burn-in is a leading block with no interior gaps. |
| V5 | EWMA initialised at `r_0²` | sample variance of the first year | Fully causal with no fitted quantity at all, which is the point of offering EWMA as an alternative. Converges within ~100 days, well inside burn-in. |
| V6 | Trailing percentile uses average ranks over an expanding window, suppressed below 252 observations | full-sample percentile; rolling 10-year window | §4.1 requires expanding and trailing. A rolling window would make "turbulent" mean something different in 1950 and 2020 for reasons unrelated to the market. |

## Trend (§4.2)

| # | Choice | Alternatives | Why |
|---|---|---|---|
| T1 | `q_t = σ̄_t² / N²` with σ̄ the **expanding** median of σ | a single full-sample median | CLAUDE.md says "trailing median", and a scalar full-sample median would be a look-ahead in a quantity that feeds every state label. Time-varying `q` is causal and the steady-state gain ≈ 1/N still holds. |
| T2 | Filter the drift of returns; a smoothed (RTS) version exists but feeds nothing | local-level filter on log price | For a near-random-walk index a local-level model on log price estimates near-zero observation noise and returns the price back unchanged. Explained on the Methods page. `tests/test_no_lookahead.py` uses the smoothed series as a **negative control** — it must fail truncation invariance, or the test would be unable to tell causal from non-causal. |
| T3 | The drift panel's y-axis is scaled to the post-burn-in sample | autoscale over everything | Burn-in drift estimates swing to several hundred percent annualised while the filter settles, which squashes the other ninety years into a flat strip. The data is unchanged; only the view is clipped. |

## States, outcomes, uncertainty (§4.3, §4.5)

| # | Choice | Alternatives | Why |
|---|---|---|---|
| S1 | Turbulent is `percentile >= threshold`; trend up is `P(β>0) >= 0.5` | strict `>` on both | Arbitrary at the boundary; fixed in one place and documented so the two legs behave the same way. |
| S2 | Days with missing inputs, or inside burn-in, are labelled `NaN`, never bucketed | default them into a state | A day we cannot classify must not quietly inflate a cell. `tests/test_base_rate.py` asserts the four states exactly partition the classifiable days. |
| S3 | Forward return reported as a simple percentage, computed as a log return | report log returns directly | The transform is monotone so medians and percentiles carry over exactly, and "+5.1%" is the quantity the reader actually wants. |
| S4 | Forward max drawdown reported as a **positive depth** | signed negative number | Reads naturally next to a credit loss figure: bigger is worse. |
| S5 | The continuous decile heatmap blanks cells with fewer than 20 days | colour every cell | A cell coloured from four observations looks exactly as confident as one built from four hundred. |
| S6 | Bootstrap: stationary (Politis-Romano) block, mean block `max(h, 63)`, on the **joint** series of state labels and outcomes | iid resampling; moving-block; resample outcomes only | Overlapping forward windows make neighbouring days heavily dependent; resampling the joint series preserves both that and the link between a day's state and its own outcome. 1,000 resamples, seed 20261208, recorded in the manifest. |
| S7 | Report the count of **distinct crash episodes** next to every rate, and flag cells below 5 | report day counts only | The day count is not the sample size. One episode supplies a crash day for every day in the months before it. This is the single most important honesty device in the report. |
| S8 | Crash days attributed to episodes via the drawdown episode containing the forward window's **trough** | attribute by the day's own position | The trough is what makes a day a crash day, so it is what identifies which episode the evidence came from. |

## Backtest (§4.7)

| # | Choice | Alternatives | Why |
|---|---|---|---|
| B1 | Signal at close *t* → position changes at close *t+1* → that position earns the return from *t+1* to *t+2* (a 2-day shift on the return weights) | 1-day shift | The literal reading of §4.7. A position that *changes* at the close of *t+1* cannot have earned the return that ended at that close. The stricter reading is also the conservative one. |
| B2 | `rule_signal` returns a strict boolean, never NaN | keep NaN for unknown days | `~` on an object-dtype Series inverts Python integers (`~True == -2`), which silently produced −1 and −2 portfolio weights — a short book, a −99.9% drawdown and a nonsense CAGR. Found by looking at the output; now impossible by construction. |
| B3 | Rolling 12-month returns via `expm1(rolling.sum(log1p))` | `rolling.apply(np.prod)` | Same number, ~40× faster, which is what keeps the 20-cell robustness grid inside the live-render budget. |
| B4 | The whole N × threshold grid is always shown, with the count of cells that beat buy-and-hold | report the chosen setting | §8. At the time of writing the rule loses on compound return in **all 20** cells; that is the finding. |

## Report and app

| # | Choice | Alternatives | Why |
|---|---|---|---|
| R1 | Light theme only, pinned in `.streamlit/config.toml`; charts commit to a light surface | ship a tuned dark variant too | One reader, one committed look. A half-tuned dark mode is worse than none. |
| R2 | State palette `#1b7f4b / #b58900 / #2d6ebd / #a5342a`, validated as a categorical set | hand-picked colours | Checked with the palette validator: lightness band, chroma floor, adjacent-pair CVD separation (worst pair amber/green, protan ΔE 9.6), normal-vision floor 19.2 and ≥3:1 contrast all pass. The original blue failed the chroma floor and was re-stepped. State identity also travels as text in every legend, table and hover, so it is never colour alone. |
| R3 | Panel-1 state shading is a one-row heatmap at 0.16 opacity, plus a full-strength ribbon below | thousands of per-run rectangle shapes | Over a century the state flips often enough that per-run shapes would be slow and visually identical. A strong wash buries the price line; the ribbon carries exact reading. |
| R4 | State map is a 2-D density histogram | scatter of all days | 24,000 overlapping dots is a solid block that hides where the mass is. |
| R5 | The Findings memo interpolates every number live from the same computations that drive the charts | write the numbers into prose | A hand-typed memo goes stale the first time the data is refreshed or a control moves. It also warns when controls are away from the declared defaults, because the *wording* was written at the defaults. |
| R6 | The pipeline quantises volatility columns to float32 and back **before** computing its reference outputs | store float64; quantise only at write time | Otherwise the pipeline's reference run and the app's live run differ in the eighth decimal, and `tests/test_consistency.py` cannot distinguish that from a real wiring bug. Found by that test. |
| R7 | **Panel 8 ("Your decisions on the map") is deferred, not built** | build it with an empty editor | Sage's call: the collaborator's dated trades are not available yet. The config switch `report.show_decisions_page` (and `SHOW_DECISIONS_PAGE` in the environment) is plumbed through `src/config.py` and defaults to false. See "Enabling panel 8" in `README.md`. |

---

## Changes to declared defaults

None. The defaults in `config/settings.yaml` are as first committed.
