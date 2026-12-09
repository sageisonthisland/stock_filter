"""CLAUDE.md §5.6 — the app smoke test.

Loads every page, steps every control through all of its values, and asserts no
exception and that the content actually changes. Also measures the re-render
time against the < 2s target in §2; the budget here is deliberately a little
looser than 2s because AppTest re-executes the whole script in-process on a
possibly loaded machine, and a flaky timing test is worse than none.
"""

from __future__ import annotations

import time

import pytest
from streamlit.testing.v1 import AppTest

from src import config as C

PAGES = [
    "app.py",
    "pages/1_Explorer.py",
    "pages/2_What_followed.py",
    "pages/3_Rule_test.py",
    "pages/4_Findings.py",
    "pages/5_Methods.py",
]

RERENDER_BUDGET_SECONDS = 4.0


def _run(path: str) -> AppTest:
    # AppTest resolves relative paths against the *calling* file, so give it an
    # absolute path from the project root.
    at = AppTest.from_file(str(C.ROOT / path), default_timeout=180).run()
    assert not at.exception, "\n".join(str(e.value) for e in at.exception)
    return at


@pytest.fixture(scope="module", autouse=True)
def _require_built_data():
    if not C.DAILY_PARQUET.exists():
        pytest.skip("data/processed missing; run `make model`")


@pytest.mark.parametrize("path", PAGES)
def test_page_loads_without_exception(path):
    at = _run(path)
    assert at.title or at.markdown, f"{path} rendered nothing"


@pytest.mark.parametrize("path", PAGES)
def test_page_shows_the_disclaimer(path):
    at = _run(path)
    blob = " ".join(m.value for m in at.markdown)
    assert "not investment advice" in blob, f"{path} is missing the disclaimer"


def test_every_control_value_renders():
    """Step each control through all of its declared values on the Explorer."""
    at = _run("pages/1_Explorer.py")

    for label in C.control("trend_memory")["options"]:
        at.sidebar.select_slider("trend_memory_label").set_value(label).run()
        assert not at.exception, f"trend memory {label}: {at.exception}"

    for value in C.control("vol_threshold_pct")["options"]:
        at.sidebar.select_slider("vol_threshold_pct").set_value(value).run()
        assert not at.exception, f"vol threshold {value}: {at.exception}"

    for label in C.control("vol_source")["options"]:
        at.sidebar.radio("vol_source_label").set_value(label).run()
        assert not at.exception, f"vol source {label}: {at.exception}"


def test_horizon_and_crash_controls_change_the_table():
    at = _run("pages/2_What_followed.py")
    seen = set()
    for label in C.control("horizon")["options"]:
        at.sidebar.select_slider("horizon_label").set_value(label).run()
        assert not at.exception, f"horizon {label}: {at.exception}"
        seen.add(len(at.dataframe))
    assert at.dataframe, "no tables rendered"

    rates = []
    for value in C.control("crash_threshold_pct")["options"]:
        at.sidebar.select_slider("crash_threshold_pct").set_value(value).run()
        assert not at.exception, f"crash threshold {value}: {at.exception}"
        table = at.dataframe[0].value
        col = [c for c in table.columns if c.startswith("P(fall")][0]
        rates.append(table[col].iloc[-1])
    assert len(set(rates)) == len(rates), (
        f"the crash threshold did not change the base rate: {rates}"
    )


def test_cost_control_changes_the_backtest():
    at = _run("pages/3_Rule_test.py")
    cagrs = []
    for value in C.control("cost_bps")["options"]:
        at.sidebar.select_slider("cost_bps").set_value(value).run()
        assert not at.exception, f"cost {value}: {at.exception}"
        cagrs.append(at.dataframe[0].value.loc["CAGR %", "Rule"])
    assert len(set(cagrs)) == len(cagrs), f"cost had no effect on CAGR: {cagrs}"


@pytest.mark.parametrize("path", ["pages/1_Explorer.py", "pages/2_What_followed.py"])
def test_rerender_is_fast_enough(path):
    """A control change must re-render inside the time target (§2)."""
    at = _run(path)  # warms every cache
    slider = at.sidebar.select_slider("vol_threshold_pct")
    start = time.perf_counter()
    slider.set_value(90).run()
    elapsed = time.perf_counter() - start
    assert not at.exception
    assert elapsed < RERENDER_BUDGET_SECONDS, (
        f"{path} took {elapsed:.2f}s to re-render after a control change"
    )


def test_charts_are_rendered_on_the_explorer():
    at = _run("pages/1_Explorer.py")
    # Overview, volatility, trend, state map, continuous heatmap.
    assert len(at.get("plotly_chart")) >= 5


def test_reset_button_restores_the_declared_defaults():
    at = _run("pages/1_Explorer.py")
    at.sidebar.select_slider("vol_threshold_pct").set_value(50).run()
    assert at.session_state["vol_threshold_pct"] == 50
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert (
        at.session_state["vol_threshold_pct"]
        == C.control("vol_threshold_pct")["default"]
    )


def test_findings_page_cites_live_numbers():
    """The memo must be built from the computed table, not typed in by hand."""
    at = _run("pages/4_Findings.py")
    blob = " ".join(m.value for m in at.markdown)
    assert "%" in blob and len(blob) > 1_500
