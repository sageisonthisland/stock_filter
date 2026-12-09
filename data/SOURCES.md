# Data sources

Written by `make data` (`scripts/fetch_data.py`). Each raw file carries its
retrieval date in the filename and is never overwritten, so a pipeline run is
reproducible from cache with no network access.

History requested from `1927-12-30`.

| Series | Source | Cached file | Retrieved | Rows |
|---|---|---|---|---|
| gspc | `yahoo:^GSPC` | `data/raw/gspc_2026-12-09.csv` | 2026-12-09 | 24,853 |
| sp500tr | `yahoo:^SP500TR` | `data/raw/sp500tr_2026-12-09.csv` | 2026-12-09 | 9,808 |
| msft | `yahoo:MSFT` | `data/raw/msft_2026-12-09.csv` | 2026-12-09 | 10,265 |
| ibm | `yahoo:IBM` | `data/raw/ibm_2026-12-09.csv` | 2026-12-09 | 16,344 |
| irx | `yahoo:^IRX` | `data/raw/irx_2026-12-09.csv` | 2026-12-09 | 16,720 |
| shiller_ie_data | `https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls` | `data/raw/shiller_ie_data_2026-12-08.xls` | 2026-12-08 | n/a |

## Notes

- **Pre-1957 S&P values** are the S&P 90 / predecessor composite spliced by the
  data vendor, not the 500-stock index. Treated as one continuous series here;
  flagged in Methods.
- **`^GSPC` closes are price-index levels: dividends are excluded.** Both the
  strategy and buy-and-hold in panel 7 are computed on the price index, so the
  comparison is internally consistent; `^SP500TR` (1988+) is shown as a
  cross-check of how much the dividend omission matters.
- **Real market closures** that look like data gaps: the March 1933 bank
  holiday and the 11-14 September 2001 closure. Both are on the known-gap list
  in `src/data.py`, so the gap check passes while still reporting them.
- **Cash return** splices FRED `DTB3` (daily, 1954+) with `TB3MS` (monthly,
  1934+); before 1934 cash earns zero.
- FRED CSVs need no API key: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES`.
