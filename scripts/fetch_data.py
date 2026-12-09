#!/usr/bin/env python3
"""`make data` — download and cache every raw series, then validate (§3).

Idempotent: a series already cached for today's retrieval date is skipped, and
no cached file is ever overwritten. Run this before `make model`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D  # noqa: E402
from src.config import settings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true",
        help="touch the network for nothing; describe and validate what is "
             "already cached, and rewrite data/SOURCES.md from it",
    )
    args = parser.parse_args(argv)

    cfg = settings()["data"]
    results: list[D.FetchResult] = []
    failures: list[tuple[str, str]] = []

    def attempt(label: str, fn):
        """Run one fetch, recording a failure rather than aborting the run.

        A single unreachable series must not stop the others from being cached
        or prevent SOURCES.md from being written — otherwise one throttled host
        blocks the whole pipeline.
        """
        try:
            res = fn()
            print(f"  {label:<12} -> {res.path.name}  "
                  f"({res.rows:,} rows, {'downloaded' if res.wrote else 'cached'})"
                  if res.rows >= 0 else
                  f"  {label:<12} -> {res.path.name}  "
                  f"({'downloaded' if res.wrote else 'cached'})", flush=True)
            results.append(res)
        except Exception as exc:
            print(f"  {label:<12} -> FAILED: {str(exc)[:120]}", flush=True)
            failures.append((label, str(exc)[:200]))

    if args.offline:
        print("== cached files (offline) ==")
        for name, url, suffix in _cached_inventory(cfg):
            try:
                path = D.latest_raw(name, suffix=suffix)
            except FileNotFoundError:
                print(f"  {name:<20} -> not cached")
                failures.append((name, "not cached"))
                continue
            rows = -1
            if suffix == "csv":
                import pandas as pd
                rows = len(pd.read_csv(path))
            print(f"  {name:<20} -> {path.name}"
                  + (f"  ({rows:,} rows)" if rows >= 0 else ""))
            results.append(
                D.FetchResult(name, path, url, D.retrieval_date(path), False, rows)
            )
        return _finish(results, failures)

    print("== Yahoo Finance ==")
    for ticker in [cfg["tickers"]["index"], cfg["tickers"]["total_return"]]:
        attempt(ticker, lambda t=ticker: D.fetch_yahoo(t, start=cfg["start"]))
    for ticker in cfg["tickers"]["stocks"] + [cfg["tickers"]["tbill_fallback"]]:
        attempt(ticker, lambda t=ticker: D.fetch_yahoo(t, start="1950-01-01"))

    print("== FRED ==")
    for i, series in enumerate(cfg["fred"]):
        if i:
            time.sleep(5)  # be a polite client; FRED throttles bursts
        attempt(series, lambda s=series: D.fetch_fred(s))

    print("== Shiller ==")
    attempt("ie_data.xls", D.fetch_shiller)

    return _finish(results, failures)


def _cached_inventory(cfg: dict) -> list[tuple[str, str, str]]:
    """(cache name, source url, suffix) for every series the project uses."""
    items = [
        (cfg["tickers"]["index"].lstrip("^").lower(),
         f"yahoo:{cfg['tickers']['index']}", "csv"),
        (cfg["tickers"]["total_return"].lstrip("^").lower(),
         f"yahoo:{cfg['tickers']['total_return']}", "csv"),
    ]
    for ticker in cfg["tickers"]["stocks"] + [cfg["tickers"]["tbill_fallback"]]:
        items.append((ticker.lstrip("^").lower(), f"yahoo:{ticker}", "csv"))
    for series in cfg["fred"]:
        items.append((f"fred_{series.lower()}", D.FRED_CSV.format(series=series), "csv"))
    items.append(("shiller_ie_data", D.SHILLER_URLS[0], "xls"))
    return items


def _finish(results: list[D.FetchResult], failures: list[tuple[str, str]]) -> int:
    sources = D.write_sources_md(results)
    print(f"\nWrote {sources.relative_to(Path.cwd())}")

    print("\n== Validation of ^GSPC (CLAUDE.md §3) ==")
    gspc = D.load_prices("gspc")
    print(f"  {len(gspc):,} rows, {gspc.index.min():%Y-%m-%d} .. {gspc.index.max():%Y-%m-%d}")
    checks = D.run_all_checks(gspc)
    for check in checks:
        print(f"  {check}")

    try:
        shiller = D.load_shiller()
        print(f"\n  Shiller: {len(shiller):,} months, "
              f"{shiller.index.min():%Y-%m} .. {shiller.index.max():%Y-%m}, "
              f"columns: {', '.join(shiller.columns)}")
    except FileNotFoundError:
        print("\n  Shiller: not cached")

    failed = [c for c in checks if not c.ok]
    if failed:
        print(f"\n{len(failed)} check(s) failed — inspect before building the model.")
        return 1
    print("\nAll data checks passed.")

    if failures:
        print(f"\n{len(failures)} series unavailable:")
        for label, msg in failures:
            print(f"  - {label}: {msg}")
        print(
            "\nThe pipeline falls back where it can (see DECISIONS.md D2, D3) and "
            "records it in the manifest. For a throttled FRED, retry slowly with:"
            "\n    bash scripts/fetch_fred_patient.sh"
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
