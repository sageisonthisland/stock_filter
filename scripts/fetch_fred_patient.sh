#!/usr/bin/env bash
# Patient FRED fetcher.
#
# FRED rate-limits a client that asks for several series in quick succession:
# it first resets HTTP/2 streams, then stops answering altogether for a while.
# This script fetches one series at a time with long pauses, skipping anything
# already cached, and is safe to re-run. `make data` uses the Python fetchers
# and only needs this on a throttled connection.
#
#   bash scripts/fetch_fred_patient.sh [retrieval-date]

set -u
cd "$(dirname "$0")/.."

DATE="${1:-$(date +%F)}"
SERIES=(DTB3 TB3MS USREC BAA AAA)
PAUSE=${PAUSE:-150}
ROUNDS=${ROUNDS:-12}

for round in $(seq 1 "$ROUNDS"); do
  missing=0
  for s in "${SERIES[@]}"; do
    lower=$(echo "$s" | tr '[:upper:]' '[:lower:]')
    f="data/raw/fred_${lower}_${DATE}.csv"
    if [ -s "$f" ]; then continue; fi
    missing=$((missing + 1))
    if curl -sSL --fail --max-time 60 \
         -A "stock-filter-research/1.0 (+local analysis script)" \
         -o "$f.part" "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$s" 2>/dev/null \
       && [ -s "$f.part" ]; then
      mv "$f.part" "$f"
      echo "[round $round] $s OK ($(wc -l < "$f") lines)"
      sleep 20
    else
      rm -f "$f.part"
      echo "[round $round] $s failed; backing off ${PAUSE}s"
      sleep "$PAUSE"
    fi
  done
  if [ "$missing" -eq 0 ]; then
    echo "all FRED series cached for $DATE"
    exit 0
  fi
done

echo "still missing series after $ROUNDS rounds" >&2
exit 1
