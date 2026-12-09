#!/usr/bin/env python3
"""`make model` — the offline pipeline (CLAUDE.md §2).

Everything slow or fitted happens here: data cleaning, the walk-forward
GJR-GARCH, the full-sample and EWMA alternatives, the Markov switching
cross-check, and the drawdown episodes. Outputs go to ``data/processed/`` as
Parquet plus a ``manifest.json`` recording retrieval dates, the fit date,
package versions and the git commit.

The app never runs any of this: it loads these files and recomputes only the
cheap, control-dependent parts.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import episodes as EP  # noqa: E402
from src import garch as G  # noqa: E402
from src import kalman as K  # noqa: E402
from src import markov as M  # noqa: E402
from src import outcomes as O  # noqa: E402
from src import states as S  # noqa: E402

TRACKED_PACKAGES = (
    "streamlit", "pandas", "numpy", "scipy", "arch", "statsmodels",
    "yfinance", "plotly", "pyarrow", "PyYAML",
)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=C.ROOT, check=False,
        )
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            cwd=C.ROOT, check=False,
        ).stdout.strip()
        if not commit:
            return "not a git repository"
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _versions() -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "absent"
    return out


def _step(label: str):
    print(f"[{time.strftime('%H:%M:%S')}] {label}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if outputs look current")
    parser.add_argument("--skip-markov-wf", action="store_true",
                        help="skip the walk-forward Markov fits (slow)")
    args = parser.parse_args(argv)

    cfg = C.settings()
    mcfg = cfg["model"]
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    started = time.time()
    warnings_log: list[str] = []
    retrieved: dict[str, str] = {}

    # ---------------------------------------------------------------- data
    _step("loading and validating ^GSPC")
    gspc = D.load_prices("gspc")
    retrieved["^GSPC"] = gspc.attrs["retrieved"]
    checks = D.run_all_checks(gspc)
    for check in checks:
        print(f"    {check}")
    failed = [c.name for c in checks if not c.ok]
    if failed and not args.force:
        print(f"\nData checks failed: {failed}. Inspect, or rerun with --force.")
        return 1
    warnings_log += [f"data check failed: {name}" for name in failed]

    close = gspc["close"]
    returns = D.log_returns_pct(close).dropna()
    _step(f"{len(returns):,} daily returns, "
          f"{returns.index[0]:%Y-%m-%d} .. {returns.index[-1]:%Y-%m-%d}")

    # ------------------------------------------------------------ volatility
    _step("GJR-GARCH(1,1)-t walk-forward (refit each year-end, expanding window)")
    wf = G.walk_forward_sigma(returns, min_fit_years=int(mcfg["garch"]["min_fit_years"]),
                              progress=False)
    _step(f"    {len(wf.params)} fits; burn-in ends {wf.burn_in_end:%Y-%m-%d}; "
          f"{int(wf.schedule['converged'].sum())}/{len(wf.schedule)} converged")

    _step("GJR-GARCH(1,1)-t full-sample fit (alternative; mild look-ahead)")
    sigma_fs, params_fs = G.full_sample_sigma(returns)

    _step(f"EWMA sigma (lambda = {mcfg['ewma_lambda']})")
    sigma_ewma = G.ewma_sigma(returns, lam=float(mcfg["ewma_lambda"]))

    min_obs = int(mcfg["min_obs_for_percentile"])
    sigmas = {
        "garch_wf": wf.sigma.rename("sigma_garch_wf"),
        "garch_fs": sigma_fs.rename("sigma_garch_fs"),
        "ewma": sigma_ewma.rename("sigma_ewma"),
    }

    daily = pd.DataFrame(index=returns.index)
    daily["close"] = close.reindex(daily.index)
    for col in ("open", "high", "low"):
        if col in gspc:
            daily[col] = gspc[col].reindex(daily.index)
    daily["ret"] = returns

    for key, sig in sigmas.items():
        daily[f"sigma_{key}"] = sig.reindex(daily.index)
        daily[f"volpct_{key}"] = G.trailing_percentile(
            sig.reindex(daily.index), min_obs=min_obs
        )
        daily[f"sbar_{key}"] = G.trailing_median(
            sig.reindex(daily.index), min_obs=min_obs
        )

    daily["is_burnin"] = daily.index <= wf.burn_in_end

    # Quantise the volatility columns to the precision that will actually be
    # committed, then promote back, so everything downstream — including this
    # script's own reference outputs — is computed from exactly the values the
    # app will read out of Parquet. Without this, the pipeline and the app
    # disagree in the eighth decimal place and the consistency test cannot
    # distinguish that from a real wiring bug.
    for col in [c for c in daily.columns
                if c.startswith(("sigma_", "volpct_", "sbar_"))]:
        daily[col] = daily[col].astype("float32").astype("float64")

    # ------------------------------------------------------- cash, recessions
    cash, cash_source = D.cash_daily_return(daily.index)
    daily["cash_ret"] = cash
    _step(f"cash return: {cash_source}")
    if cash_source.startswith(("FALLBACK", "NONE")):
        warnings_log.append(f"cash return source is a fallback: {cash_source}")
    else:
        retrieved["FRED DTB3"] = D.load_fred("DTB3").attrs["retrieved"]
        retrieved["FRED TB3MS"] = D.load_fred("TB3MS").attrs["retrieved"]

    usrec, usrec_source = D.recession_flag(daily.index)
    daily["usrec"] = usrec
    _step(f"recession flag: {usrec_source}")
    if usrec_source.startswith("FALLBACK"):
        warnings_log.append(f"recession flag source is a fallback: {usrec_source}")
    else:
        retrieved["FRED USREC"] = D.load_fred("USREC").attrs["retrieved"]

    # --------------------------------------------------------------- Markov
    _step("Markov switching cross-check on weekly returns")
    weekly = M.weekly_log_returns(close, freq=str(mcfg["markov"]["frequency"]))
    markov_frame = pd.DataFrame(index=weekly.index)
    markov_frame["ret_w"] = weekly
    fs_fit = M.fit_full_sample(weekly)
    markov_frame["p_high_vol_fs"] = fs_fit.p_high_vol
    _step(f"    full-sample fit: high-variance regime = {fs_fit.high_state}, "
          f"converged={fs_fit.converged}, {fs_fit.n_obs:,} weeks")

    markov_params = {f"fs_{k}": float(v) for k, v in fs_fit.params.items()}
    wf_fit = None
    if bool(mcfg["markov"]["walk_forward"]) and not args.skip_markov_wf:
        try:
            wf_fit = M.fit_walk_forward(
                weekly, min_years=int(mcfg["markov"]["walk_forward_min_years"])
            )
            markov_frame["p_high_vol_wf"] = wf_fit.p_high_vol
            n_bad = int((~wf_fit.fit_log["converged"]).sum()) if wf_fit.fit_log is not None else 0
            _step(f"    walk-forward: {len(wf_fit.fit_log)} annual fits, "
                  f"{n_bad} fell back to the previous year's parameters")
            if n_bad:
                warnings_log.append(
                    f"{n_bad} walk-forward Markov fits did not converge and reused "
                    "the previous year's parameters"
                )
        except Exception as exc:
            warnings_log.append(f"walk-forward Markov fit failed: {exc}")
            print(f"    WARNING: walk-forward Markov fit failed: {exc}")

    for col in ("p_high_vol_fs", "p_high_vol_wf"):
        if col in markov_frame:
            daily[col] = (
                M.to_daily(markov_frame[col], daily.index)
                .astype("float32").astype("float64")
            )

    # ------------------------------------------------------------- episodes
    _step("drawdown episodes")
    eps = EP.find_episodes(close, min_depth=0.10)
    _step(f"    {len(eps)} episodes of 10% or more; "
          f"{int((eps['depth'] <= -0.20).sum())} of 20% or more")

    # ------------------------------------------- reference run (default settings)
    _step("reference run at the declared default settings")
    defaults = C.default_controls()
    sig_col, pct_col, sbar_col = C.VOL_SOURCE_COLUMNS[defaults["vol_source"]]
    kal = K.filter_drift(
        daily["ret"], daily[sig_col], daily[sbar_col], defaults["trend_memory_days"]
    )
    valid = ~daily["is_burnin"]
    state = S.classify(kal.p_up, daily[pct_col], defaults["vol_threshold_pct"], valid=valid)
    out = O.forward_outcomes(
        daily["close"], defaults["horizon_days"], defaults["crash_threshold_pct"]
    )
    table = O.outcome_table(state, out)
    weighted, base = O.base_rate_identity(table)
    _step(f"    base-rate identity: weighted {weighted:.6f} vs unconditional {base:.6f}")
    if abs(weighted - base) > 1e-9:
        warnings_log.append(
            f"base-rate identity off by {abs(weighted - base):.2e} at default settings"
        )

    reference = pd.DataFrame(
        {
            "beta": kal.beta, "beta_ann": kal.beta_ann, "sd": kal.sd,
            "z": kal.z, "p_up": kal.p_up, "q": kal.q,
            "state": state.astype("object"),
            "fwd_log_ret": out.fwd_log_ret, "fwd_mdd": out.fwd_mdd,
            "crash": out.crash, "episode_of_trough": out.episode_of_trough,
        }
    )

    # ------------------------------------------------------- side-car series
    side: dict[str, pd.DataFrame] = {}
    try:
        tr = D.load_prices("sp500tr")
        retrieved["^SP500TR"] = tr.attrs["retrieved"]
        side["sp500tr"] = tr[["close"]].copy()
    except FileNotFoundError as exc:
        warnings_log.append(f"^SP500TR missing ({exc}); the 1988+ total-return cross-check is off.")

    try:
        shiller = D.load_shiller()
        retrieved["Shiller ie_data.xls"] = shiller.attrs["retrieved"]
        side["shiller"] = shiller
        _step(f"    Shiller monthly data through {shiller.index[-1]:%Y-%m}")
        warnings_log.append(
            f"Shiller workbook's last month is {shiller.index[-1]:%Y-%m}; the public "
            "mirror lags the present."
        )
    except FileNotFoundError as exc:
        warnings_log.append(f"Shiller data missing ({exc}).")

    stock_frames = []
    for ticker in cfg["data"]["tickers"]["stocks"]:
        try:
            frame = D.load_prices(ticker.lower())
            retrieved[ticker] = frame.attrs["retrieved"]
            stock_frames.append(frame[["close"]].rename(columns={"close": ticker}))
        except FileNotFoundError:
            warnings_log.append(f"{ticker} price history missing.")
    if stock_frames:
        side["stocks"] = pd.concat(stock_frames, axis=1, sort=True)

    # ----------------------------------------------------------------- write
    _step("writing data/processed/")
    float32_cols = [c for c in daily.columns
                    if c.startswith(("sigma_", "volpct_", "sbar_", "p_high_vol"))]
    for col in float32_cols:
        daily[col] = daily[col].astype("float32")
    daily["cash_ret"] = daily["cash_ret"].astype("float64")

    daily.to_parquet(C.DAILY_PARQUET, index=True)
    reference.to_parquet(C.REFERENCE_PARQUET, index=True)
    markov_frame.to_parquet(C.MARKOV_PARQUET, index=True)
    eps.to_parquet(C.EPISODES_PARQUET, index=False)
    table.to_parquet(C.DATA_PROCESSED / "reference_outcome_table.parquet", index=False)

    params_rows = [p.as_dict() | {"kind": "walk-forward"} for p in wf.params]
    params_rows.append(params_fs.as_dict() | {"kind": "full-sample"})
    pd.DataFrame(params_rows).to_parquet(C.GARCH_PARAMS_PARQUET, index=False)

    for name, frame in side.items():
        frame.to_parquet(C.DATA_PROCESSED / f"{name}.parquet", index=True)

    elapsed = time.time() - started
    manifest = {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "build_seconds": round(elapsed, 1),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "data_retrieved": retrieved,
        "sources": {"cash_return": cash_source, "recession_flag": usrec_source},
        "sample": {
            "first_return": daily.index[0].strftime("%Y-%m-%d"),
            "last_return": daily.index[-1].strftime("%Y-%m-%d"),
            "n_days": int(len(daily)),
            "burn_in_end": wf.burn_in_end.strftime("%Y-%m-%d"),
            "n_days_after_burn_in": int((~daily["is_burnin"]).sum()),
        },
        "garch": {
            "model": "GJR-GARCH(1,1), Student-t errors, constant mean",
            "returns": "100 * ln(P_t / P_{t-1}), percent",
            "walk_forward_fits": int(len(wf.params)),
            "walk_forward_converged": int(wf.schedule["converged"].sum()),
            "first_fit_through": wf.params[0].fit_end.strftime("%Y-%m-%d"),
            "full_sample_params": {
                k: (v if not isinstance(v, pd.Timestamp) else v.strftime("%Y-%m-%d"))
                for k, v in params_fs.as_dict().items()
            },
        },
        "markov": {
            "frequency": str(mcfg["markov"]["frequency"]),
            "n_weeks": int(len(weekly)),
            "full_sample_params": markov_params,
            "walk_forward": wf_fit is not None,
        },
        "episodes": {
            "n_10pct_or_more": int(len(eps)),
            "n_20pct_or_more": int((eps["depth"] <= -0.20).sum()),
        },
        "defaults": {k: (v if not isinstance(v, pd.Timestamp) else str(v))
                     for k, v in defaults.items()},
        "bootstrap": cfg["bootstrap"],
        "base_rate_identity": {"weighted": weighted, "unconditional": base},
        "warnings": warnings_log,
    }
    C.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    print()
    for path in sorted(C.DATA_PROCESSED.glob("*")):
        print(f"    {path.relative_to(C.ROOT)}  {path.stat().st_size / 1024:,.0f} KB")
    print(f"\nBuilt in {elapsed:.1f}s.")
    if warnings_log:
        print(f"\n{len(warnings_log)} warning(s) recorded in the manifest:")
        for w in warnings_log:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
