# S&P 500 State Explorer
#
#   make venv          one-time environment setup
#   make data          download + cache raw series (data/raw/, never overwrites)
#   make data-offline  rewrite data/SOURCES.md + re-run checks from the cache only
#   make data-fred     slow, polite retry loop for a throttled FRED
#   make model         offline pipeline: GARCH walk-forward, Markov, episodes
#   make app           run the Streamlit app locally
#   make test          run the validation suite (add test-all for the slow checks)
#   make charts        every figure to standalone HTML under build/charts
#
# NixOS note: manylinux wheels (numpy, pyarrow, scipy) need libstdc++ at
# runtime. If nix-ld's library directory exists we put it on LD_LIBRARY_PATH
# automatically; on a normal Linux/macOS box this is a no-op.

PY        := .venv/bin/python
PIP       := .venv/bin/pip
STREAMLIT := .venv/bin/streamlit

NIX_LD_LIB := /run/current-system/sw/share/nix-ld/lib
ifneq ($(wildcard $(NIX_LD_LIB)),)
export LD_LIBRARY_PATH := $(NIX_LD_LIB)$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH),)
endif

export PYTHONPATH := .

.PHONY: all venv data data-offline data-fred model model-force app test test-all \
        charts clean-processed help

all: model

help:
	@grep -E '^#   make' $(MAKEFILE_LIST) | sed 's/^#   //'

venv:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# Download and cache raw series. Idempotent: files already present for today's
# retrieval date are left alone, and older cached files are never overwritten.
data:
	$(PY) scripts/fetch_data.py

# Rebuild data/SOURCES.md and re-run the data checks from the cache alone,
# without touching the network. Useful when a source is throttling.
data-offline:
	$(PY) scripts/fetch_data.py --offline

# Slow, polite retry loop for FRED when it is rate-limiting this machine.
data-fred:
	bash scripts/fetch_fred_patient.sh

# Everything slow and fitted. Reads data/raw/, writes data/processed/.
model:
	$(PY) scripts/build_model.py

# Force a full refit even if processed outputs look current.
model-force:
	$(PY) scripts/build_model.py --force

app:
	$(STREAMLIT) run app.py

test:
	$(PY) -m pytest tests -q -m "not slow"

# Includes the expensive truncation / walk-forward refit checks.
test-all:
	$(PY) -m pytest tests -q

# Every figure to standalone HTML under build/charts, for review or sharing.
# STOCK_FILTER_NO_WEBGL makes the long series render as SVG, so the files also
# work in a headless browser with no GPU.
charts:
	STOCK_FILTER_NO_WEBGL=1 $(PY) scripts/render_charts.py --out build/charts

clean-processed:
	rm -f data/processed/*.parquet data/processed/manifest.json
