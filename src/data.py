"""Data retrieval, caching, loading, and validation (CLAUDE.md §3).

Retrieval is deliberately separate from loading. Downloads land in
``data/raw/<name>_<YYYY-MM-DD>.csv`` where the date is the *retrieval* date;
an existing file is never overwritten. Loading always picks the newest cached
file for a series, so the offline pipeline is reproducible from cache with no
network access.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import shutil
import subprocess
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import DATA_RAW, ROOT, settings

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
# Shiller's workbook is served from two places. The shillerdata.com download
# (wsimg) is the fresher of the two; the Yale page keeps an older copy. Both
# lag the present by a year or more, which is fine for a long-horizon
# cross-check but is stated in SOURCES.md and on the Methods page.
SHILLER_URLS = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
    "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
)
USER_AGENT = "stock-filter-research/1.0 (+local analysis script)"

# Market closures longer than a week that are real history, not data errors
# (CLAUDE.md §3). Keyed by the first missing stretch's preceding trading day.
KNOWN_GAPS = {
    "1933-03-03": "Roosevelt bank holiday (6-13 March 1933)",
    "2001-09-10": "NYSE closed 11-14 September 2001",
    "1929-11-01": "Exchange closed to clear backlog after the October 1929 crash",
    "1945-08-10": "VJ-Day and related holidays",
}
# Daily moves beyond 15% that are real (CLAUDE.md §3).
KNOWN_EXTREME_DAYS = {
    "1929-10-28", "1929-10-29", "1929-10-30", "1929-10-31",
    "1929-11-06", "1929-11-14", "1931-10-05", "1931-10-06", "1931-09-21",
    "1932-08-03", "1933-03-15", "1933-04-19", "1933-07-20", "1933-07-21",
    "1937-10-18", "1940-05-14",
    "1987-10-19", "1987-10-20", "1987-10-21",
    "2008-10-13", "2008-10-15", "2008-10-28", "2008-12-01",
    "2020-03-12", "2020-03-16", "2020-03-24",
}


# --------------------------------------------------------------------------
# raw cache plumbing
# --------------------------------------------------------------------------

def _today() -> str:
    return dt.date.today().isoformat()


def raw_path(name: str, retrieved: str | None = None, suffix: str = "csv") -> Path:
    return DATA_RAW / f"{name}_{retrieved or _today()}.{suffix}"


def latest_raw(name: str, suffix: str = "csv") -> Path:
    """Newest cached file for ``name``, by the retrieval date in the filename."""
    pattern = re.compile(rf"^{re.escape(name)}_(\d{{4}}-\d{{2}}-\d{{2}})\.{suffix}$")
    hits: list[tuple[str, Path]] = []
    for path in DATA_RAW.glob(f"{name}_*.{suffix}"):
        m = pattern.match(path.name)
        if m:
            hits.append((m.group(1), path))
    if not hits:
        raise FileNotFoundError(
            f"No cached raw file for '{name}' in {DATA_RAW}. Run `make data` first."
        )
    return max(hits)[1]


def retrieval_date(path: Path) -> str:
    m = re.search(r"_(\d{4}-\d{2}-\d{2})\.", path.name)
    return m.group(1) if m else "unknown"


def _write_once(path: Path, payload: bytes) -> tuple[Path, bool]:
    """Write ``payload`` unless ``path`` already exists.

    Returns (path, wrote). Never overwrites: a cached retrieval is a dated
    historical record.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path, False
    path.write_bytes(payload)
    return path, True


# --------------------------------------------------------------------------
# fetchers (network; offline pipeline only, never the app)
# --------------------------------------------------------------------------

def _get_requests(url: str, timeout: int) -> bytes:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp.content


def _get_curl(url: str, timeout: int) -> bytes:
    """GET via the `curl` binary.

    Some sandboxed/proxied networks (this development box included) stall
    urllib3 connections while `curl` succeeds, so it is kept as a fallback
    transport. Raw downloads happen once and are then cached, so the transport
    is irrelevant to reproducibility.
    """
    exe = shutil.which("curl")
    if exe is None:
        raise RuntimeError("curl not available")
    proc = subprocess.run(
        [exe, "-sSL", "--fail", "--http1.1", "--max-time", str(timeout), "-A", USER_AGENT, url],
        capture_output=True, check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"curl exited {proc.returncode}: {proc.stderr.decode(errors='replace')[:200]}"
        )
    return proc.stdout


def _get(url: str, timeout: int = 60, attempts: int = 6, verbose: bool = True) -> bytes:
    """GET with transport fallback and exponential backoff.

    FRED throttles repeated hits from one client (stream resets, then silent
    timeouts), so be patient rather than fast: raw downloads are a one-time
    cost and everything afterwards runs from cache.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        for transport in (_get_requests, _get_curl):
            try:
                return transport(url, timeout)
            except Exception as exc:
                last = exc
        if attempt < attempts:
            wait = min(120, 10 * 2 ** (attempt - 1))
            if verbose:
                print(f"    retry {attempt}/{attempts - 1} in {wait}s "
                      f"({type(last).__name__}: {str(last)[:70]})", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"GET failed after {attempts} attempts: {url}") from last


@dataclass
class FetchResult:
    name: str
    path: Path
    url: str
    retrieved: str
    wrote: bool
    rows: int


def fetch_yahoo(ticker: str, start: str, name: str | None = None) -> FetchResult:
    """Daily OHLC(V) for ``ticker`` from Yahoo Finance via yfinance."""
    import yfinance as yf

    name = name or ticker.lstrip("^").lower()
    path = raw_path(name)
    if path.exists():
        cached = pd.read_csv(path)
        return FetchResult(name, path, f"yahoo:{ticker}", retrieval_date(path), False, len(cached))

    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    frame = yf.download(
        ticker, start=start, end=end,
        auto_adjust=False, progress=False, multi_level_index=False, actions=False,
    )
    if frame is None or frame.empty:
        raise RuntimeError(f"Yahoo returned no rows for {ticker}")
    frame = frame.rename_axis("date").reset_index()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    path, wrote = _write_once(path, buf.getvalue().encode())
    return FetchResult(name, path, f"yahoo:{ticker}", retrieval_date(path), wrote, len(frame))


def fetch_fred(series: str) -> FetchResult:
    """A FRED series as CSV (no API key needed)."""
    name = f"fred_{series.lower()}"
    path = raw_path(name)
    url = FRED_CSV.format(series=series)
    if path.exists():
        cached = pd.read_csv(path)
        return FetchResult(name, path, url, retrieval_date(path), False, len(cached))
    # Deliberately impatient: when FRED is throttling, `make data` should fail
    # fast and let the caller fall back, rather than sitting on five series for
    # an hour. `scripts/fetch_fred_patient.sh` is the slow, polite path.
    path, wrote = _write_once(path, _get(url, timeout=30, attempts=2))
    return FetchResult(name, path, url, retrieval_date(path), wrote, len(pd.read_csv(path)))


def fetch_shiller() -> FetchResult:
    """Shiller's long monthly dataset (``ie_data.xls``)."""
    name = "shiller_ie_data"
    path = raw_path(name, suffix="xls")
    if path.exists():
        return FetchResult(name, path, SHILLER_URLS[0], retrieval_date(path), False, -1)
    last_err: Exception | None = None
    for url in SHILLER_URLS:
        try:
            path, wrote = _write_once(path, _get(url, timeout=180, attempts=2))
            return FetchResult(name, path, url, retrieval_date(path), wrote, -1)
        except Exception as exc:  # try the mirror
            last_err = exc
    raise RuntimeError(f"Could not download Shiller data: {last_err}")


# --------------------------------------------------------------------------
# loaders (cache only; no network)
# --------------------------------------------------------------------------

def load_prices(name: str) -> pd.DataFrame:
    """Cached Yahoo OHLC for ``name`` as a date-indexed frame.

    Columns are lower-cased; ``close`` is the unadjusted close (the price
    index, dividends excluded — stated plainly in Methods).
    """
    path = latest_raw(name)
    frame = pd.read_csv(path, parse_dates=["date"])
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    frame = frame.set_index("date").sort_index()
    keep = [c for c in ("open", "high", "low", "close", "adj_close", "volume") if c in frame]
    frame = frame[keep].astype("float64")
    frame.attrs["source_path"] = str(path)
    frame.attrs["retrieved"] = retrieval_date(path)
    return frame.dropna(subset=["close"])


def load_fred(series: str) -> pd.Series:
    """A cached FRED series as a date-indexed float Series."""
    path = latest_raw(f"fred_{series.lower()}")
    frame = pd.read_csv(path)
    date_col = frame.columns[0]
    frame[date_col] = pd.to_datetime(frame[date_col])
    out = (
        frame.set_index(date_col)[frame.columns[1]]
        .replace(".", np.nan)
        .astype("float64")
        .rename(series)
        .sort_index()
    )
    out.index.name = "date"
    out.attrs["retrieved"] = retrieval_date(path)
    return out


def load_shiller() -> pd.DataFrame:
    """Shiller's monthly series: price, dividend, earnings, CPI, CAPE.

    The workbook's ``Date`` column is a decimal year-month (1871.01 .. ), which
    is parsed back to a month-end timestamp.
    """
    path = latest_raw("shiller_ie_data", suffix="xls")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas deprecates the xlrd engine
        raw = pd.read_excel(path, sheet_name="Data", header=None, engine="xlrd")

    # The header row is the one whose first cell is literally "Date".
    header_row = None
    for i in range(min(20, len(raw))):
        if str(raw.iloc[i, 0]).strip().lower() == "date":
            header_row = i
            break
    if header_row is None:
        raise RuntimeError(f"Could not locate the header row in {path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = pd.read_excel(path, sheet_name="Data", header=header_row, engine="xlrd")
    frame = frame.rename(columns=lambda c: str(c).strip())
    frame = frame[pd.to_numeric(frame["Date"], errors="coerce").notna()].copy()
    date_num = pd.to_numeric(frame["Date"])
    year = np.floor(date_num + 1e-9).astype(int)
    # ".01" is January; the workbook writes October as ".1", so scale by 100
    # and round rather than reading the decimal digits literally.
    month = np.rint((date_num - year) * 100).astype(int)
    month = np.clip(month, 1, 12)
    idx = pd.to_datetime(
        {"year": year, "month": month, "day": 1}
    ) + pd.offsets.MonthEnd(0)

    def pick(*candidates: str) -> pd.Series | None:
        for cand in candidates:
            for col in frame.columns:
                if str(col).strip().lower() == cand.lower():
                    return pd.to_numeric(frame[col], errors="coerce")
        return None

    out = pd.DataFrame(index=pd.DatetimeIndex(idx, name="date"))
    for target, cands in {
        "price": ("P", "Price"),
        "dividend": ("D", "Dividend"),
        "earnings": ("E", "Earnings"),
        "cpi": ("CPI",),
        "long_rate": ("Rate GS10", "Long Interest Rate GS10", "RLONG"),
        "real_price": ("Real Price",),
        "real_dividend": ("Real Dividend",),
        "cape": ("CAPE", "P/E10"),
    }.items():
        series = pick(*cands)
        if series is not None:
            out[target] = series.to_numpy()
    out.attrs["retrieved"] = retrieval_date(path)
    return out.dropna(how="all")


# --------------------------------------------------------------------------
# derived series
# --------------------------------------------------------------------------

def log_returns_pct(close: pd.Series) -> pd.Series:
    """r_t = 100 * ln(P_t / P_{t-1}), in percent (CLAUDE.md §4).

    Percent scaling keeps the GARCH optimizer well conditioned.
    """
    out = 100.0 * np.log(close / close.shift(1))
    return out.rename("ret")


def cash_daily_return(index: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    """Daily simple return on 3-month T-bills, aligned to ``index``.

    Returns ``(series, source_label)``; the label is recorded in the manifest
    and shown on the Rule test page, because which source was used changes the
    cash leg of the backtest.

    Preferred (CLAUDE.md §4.7): FRED ``DTB3`` (daily, 1954+) where available,
    ``TB3MS`` (monthly, 1934+) across 1934-1953, zero before 1934. Fallback,
    used only when the FRED cache is absent: Yahoo ``^IRX`` (13-week bill
    discount rate, 1960+), zero before — which understates cash for 1934-1959
    and so understates the rule's return. Rerun `make data` once FRED is
    reachable and rebuild to remove the fallback.

    A quoted annualised yield y (percent) becomes y/100/252 per day: simple
    accrual on a 252-day year. Yields are forward-filled across non-quote days
    only, never back-filled, so nothing uses a future quote.
    """
    try:
        dtb3 = load_fred("DTB3").dropna()
        tb3ms = load_fred("TB3MS").dropna()
    except FileNotFoundError:
        return _cash_from_irx(index)

    daily = dtb3.reindex(index.union(dtb3.index)).ffill().reindex(index)
    monthly = tb3ms.reindex(index.union(tb3ms.index)).ffill().reindex(index)
    yld = daily.where(daily.notna(), monthly)
    yld = yld.where(index >= pd.Timestamp("1934-01-01"), 0.0).fillna(0.0)
    label = (
        "FRED DTB3 (daily, 1954+) spliced with TB3MS (monthly, 1934-1953); "
        "zero before 1934"
    )
    return (yld / 100.0 / 252.0).rename("cash_ret"), label


def _cash_from_irx(index: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    try:
        irx = load_prices("irx")["close"].dropna()
    except FileNotFoundError:
        return (
            pd.Series(0.0, index=index, name="cash_ret"),
            "NONE — cash earns 0% throughout (no T-bill series cached)",
        )
    yld = irx.reindex(index.union(irx.index)).ffill().reindex(index).fillna(0.0)
    label = (
        f"FALLBACK: Yahoo ^IRX 13-week bill rate from "
        f"{irx.index[0]:%Y-%m-%d}; zero before that. FRED DTB3/TB3MS were not "
        "cached when this was built."
    )
    return (yld / 100.0 / 252.0).rename("cash_ret"), label


# NBER business-cycle peaks and troughs covering the sample, as published by
# the NBER's Business Cycle Dating Committee. Used only when FRED's USREC
# series is not cached: USREC *is* this list expanded to a monthly 0/1
# indicator, so the shading is the same information from the primary source.
NBER_RECESSIONS = (
    ("1929-08", "1933-03"), ("1937-05", "1938-06"), ("1945-02", "1945-10"),
    ("1948-11", "1949-10"), ("1953-07", "1954-05"), ("1957-08", "1958-04"),
    ("1960-04", "1961-02"), ("1969-12", "1970-11"), ("1973-11", "1975-03"),
    ("1980-01", "1980-07"), ("1981-07", "1982-11"), ("1990-07", "1991-03"),
    ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04"),
)


def recession_flag(index: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    """NBER recession indicator on ``index``; returns ``(flag, source_label)``."""
    try:
        usrec = load_fred("USREC").dropna()
    except FileNotFoundError:
        flag = pd.Series(0, index=index, dtype="int8")
        for start, end in NBER_RECESSIONS:
            lo = pd.Timestamp(start)
            hi = pd.Timestamp(end) + pd.offsets.MonthEnd(0)
            flag[(index >= lo) & (index <= hi)] = 1
        return flag.rename("usrec"), (
            "FALLBACK: NBER published peak/trough dates (FRED USREC not cached)"
        )
    out = usrec.reindex(index.union(usrec.index)).ffill().reindex(index).fillna(0.0)
    return out.astype("int8").rename("usrec"), "FRED USREC (NBER, monthly)"


def recession_spans(
    flag: pd.Series,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous recession spans in a 0/1 flag, for chart shading."""
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    values = flag.to_numpy()
    dates = flag.index
    start: pd.Timestamp | None = None
    for i, value in enumerate(values):
        if value == 1 and start is None:
            start = dates[i]
        elif value == 0 and start is not None:
            spans.append((start, dates[i]))
            start = None
    if start is not None:
        spans.append((start, dates[-1]))
    return spans


# --------------------------------------------------------------------------
# validation (mirrored by tests/test_data_checks.py)
# --------------------------------------------------------------------------

@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    offenders: pd.DataFrame | None = None

    def __str__(self) -> str:
        return f"[{'ok  ' if self.ok else 'FAIL'}] {self.name}: {self.detail}"


def check_no_duplicate_dates(frame: pd.DataFrame) -> CheckResult:
    dupes = frame.index[frame.index.duplicated()]
    return CheckResult(
        "no duplicate dates",
        len(dupes) == 0,
        "none" if len(dupes) == 0 else f"{len(dupes)} duplicated: {list(dupes[:5])}",
    )


def check_monotone_dates(frame: pd.DataFrame) -> CheckResult:
    ok = bool(frame.index.is_monotonic_increasing)
    return CheckResult("dates monotone increasing", ok, "yes" if ok else "no")


def check_extreme_returns(close: pd.Series, limit_pct: float = 15.0) -> CheckResult:
    """Flag |daily return| > ``limit_pct``; known real days are not failures."""
    ret = log_returns_pct(close).dropna()
    big = ret[ret.abs() > limit_pct]
    unexplained = big[~big.index.strftime("%Y-%m-%d").isin(KNOWN_EXTREME_DAYS)]
    table = pd.DataFrame({"ret_pct": big, "known": big.index.strftime("%Y-%m-%d").isin(KNOWN_EXTREME_DAYS)})
    return CheckResult(
        f"no unexplained |return| > {limit_pct}%",
        len(unexplained) == 0,
        f"{len(big)} days beyond the limit, {len(unexplained)} not on the known list"
        + ("" if len(unexplained) == 0 else f": {list(unexplained.index.strftime('%Y-%m-%d')[:8])}"),
        table,
    )


def check_calendar_gaps(index: pd.DatetimeIndex, max_days: int = 5) -> CheckResult:
    """Flag gaps longer than ``max_days`` business days between consecutive rows."""
    bdays = np.busday_count(
        index[:-1].values.astype("datetime64[D]"), index[1:].values.astype("datetime64[D]")
    )
    big = pd.DataFrame(
        {"from": index[:-1], "to": index[1:], "business_days": bdays}
    )
    big = big[big["business_days"] > max_days].copy()
    big["known"] = big["from"].dt.strftime("%Y-%m-%d").isin(KNOWN_GAPS)
    unexplained = big[~big["known"]]
    return CheckResult(
        f"no unexplained gaps > {max_days} business days",
        len(unexplained) == 0,
        f"{len(big)} gaps beyond the limit, {len(unexplained)} not on the known list"
        + (
            ""
            if len(unexplained) == 0
            else ": " + ", ".join(
                f"{a:%Y-%m-%d}->{b:%Y-%m-%d} ({d}d)"
                for a, b, d in unexplained[["from", "to", "business_days"]].itertuples(index=False)
            )
        ),
        big,
    )


def check_positive_prices(close: pd.Series) -> CheckResult:
    bad = close[(close <= 0) | ~np.isfinite(close)]
    return CheckResult(
        "all closes positive and finite", len(bad) == 0,
        "yes" if len(bad) == 0 else f"{len(bad)} bad values",
    )


def run_all_checks(frame: pd.DataFrame) -> list[CheckResult]:
    """Every §3 data check, in one call. Used by the pipeline and by tests."""
    return [
        check_no_duplicate_dates(frame),
        check_monotone_dates(frame),
        check_positive_prices(frame["close"]),
        check_extreme_returns(frame["close"]),
        check_calendar_gaps(frame.index),
    ]


def write_sources_md(results: list[FetchResult], path: Path | None = None) -> Path:
    """Record source URL and retrieval date for every cached series (§3)."""
    path = path or (ROOT / "data" / "SOURCES.md")
    cfg = settings()["data"]
    lines = [
        "# Data sources",
        "",
        "Written by `make data` (`scripts/fetch_data.py`). Each raw file carries its",
        "retrieval date in the filename and is never overwritten, so a pipeline run is",
        "reproducible from cache with no network access.",
        "",
        f"History requested from `{cfg['start']}`.",
        "",
        "| Series | Source | Cached file | Retrieved | Rows |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        rows = "n/a" if r.rows < 0 else f"{r.rows:,}"
        lines.append(
            f"| {r.name} | `{r.url}` | `{r.path.relative_to(ROOT)}` | {r.retrieved} | {rows} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- **Pre-1957 S&P values** are the S&P 90 / predecessor composite spliced by the",
        "  data vendor, not the 500-stock index. Treated as one continuous series here;",
        "  flagged in Methods.",
        "- **`^GSPC` closes are price-index levels: dividends are excluded.** Both the",
        "  strategy and buy-and-hold in panel 7 are computed on the price index, so the",
        "  comparison is internally consistent; `^SP500TR` (1988+) is shown as a",
        "  cross-check of how much the dividend omission matters.",
        "- **Real market closures** that look like data gaps: the March 1933 bank",
        "  holiday and the 11-14 September 2001 closure. Both are on the known-gap list",
        "  in `src/data.py`, so the gap check passes while still reporting them.",
        "- **Cash return** splices FRED `DTB3` (daily, 1954+) with `TB3MS` (monthly,",
        "  1934+); before 1934 cash earns zero.",
        "- FRED CSVs need no API key: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES`.",
    ]
    path.write_text("\n".join(lines) + "\n")
    return path
