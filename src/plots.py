"""Every figure in the report (CLAUDE.md §7: plots live here and are testable).

Each function takes plain pandas/numpy input and returns a Plotly figure, so
the app pages stay thin and a test can build a chart without a browser.

Conventions, applied once in ``_base_layout`` and then inherited:

* long daily series use ``Scattergl`` (WebGL); downsampling, where it happens,
  is for display only and is labelled
* one y-axis per panel — two measures of different scale become two rows,
  never two scales on one frame
* state identity always travels with its text label (legend, hover, table), so
  colour is never the only carrier
* the state palette is the validated categorical set in ``src.config``
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import (
    DIVERGING,
    GRID,
    INK,
    INK_MUTED,
    RECESSION_FILL,
    SEQ_RED,
    SERIES_PRIMARY,
    SERIES_SECONDARY,
    STATE_COLORS,
    STATE_LABELS,
    STATE_ORDER,
    SURFACE,
)

def _no_webgl() -> bool:
    return os.environ.get("STOCK_FILTER_NO_WEBGL", "").strip().lower() in {
        "1", "true", "yes", "on"
    }


def Line(**kwargs):  # noqa: N802 - reads as a trace constructor at call sites
    """A line trace: WebGL by default, SVG when WebGL is unavailable.

    The daily series here run to ~25,000 points, where ``Scattergl`` is the
    right choice and is what CLAUDE.md §2 asks for. But WebGL is not always
    there — a headless browser without a GPU, or a viewer who has disabled it,
    renders a ``Scattergl`` trace as nothing at all, silently. Setting
    ``STOCK_FILTER_NO_WEBGL=1`` swaps in the SVG renderer, which is slower but
    always draws. Used by `scripts/render_charts.py` for screenshots.
    """
    return (go.Scatter if _no_webgl() else go.Scattergl)(**kwargs)


FONT = dict(family="Inter, Helvetica Neue, Arial, sans-serif", size=12, color=INK)
AXIS = dict(
    showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
    linecolor=GRID, ticks="outside", tickcolor=GRID, ticklen=4,
    title_font=dict(size=11, color=INK_MUTED), tickfont=dict(size=11, color=INK_MUTED),
)


def _base_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=FONT,
        # The horizontal legend sits in the margin above the plot; when there
        # is also a title it needs room for both, stacked, or they collide.
        margin=dict(l=56, r=20, t=76 if title else 34, b=40),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font_size=11),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.015, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11), itemsizing="constant",
        ),
    )
    if title:
        fig.update_layout(
            title=dict(
                text=title, font=dict(size=13, color=INK),
                x=0, xanchor="left", yref="container", y=0.97, yanchor="top",
            )
        )
    fig.update_xaxes(**AXIS)
    fig.update_yaxes(**AXIS)
    return fig


def _state_codes(state: pd.Series) -> np.ndarray:
    return pd.Categorical(state, categories=STATE_ORDER).codes.astype("float64")


def _state_colorscale() -> list[list]:
    """Discrete 4-band colorscale for a state-code heatmap."""
    n = len(STATE_ORDER)
    scale: list[list] = []
    for i, name in enumerate(STATE_ORDER):
        scale.append([i / n, STATE_COLORS[name]])
        scale.append([(i + 1) / n, STATE_COLORS[name]])
    return scale


def _state_background(
    dates: pd.DatetimeIndex,
    state: pd.Series,
    opacity: float = 0.30,
    y_range: tuple[float, float] = (0.0, 1.0),
) -> go.Heatmap:
    """A one-row heatmap used as the state-shaded panel background.

    Drawn as a trace rather than thousands of rectangle shapes: the state flips
    often enough over 100 years that per-run shapes would be both slow and
    visually identical.

    ``y_range`` must be given in the target axis's *data* units. On the log
    price axis that means the price bounds — a default of (0, 1) would paint a
    sliver at the bottom of the panel and leave the rest unshaded, which is
    exactly what it did before this argument existed.
    """
    codes = _state_codes(state)
    codes = np.where(codes < 0, np.nan, codes)
    return go.Heatmap(
        x=dates, y=list(y_range), z=[codes],
        colorscale=_state_colorscale(), zmin=-0.5, zmax=len(STATE_ORDER) - 0.5,
        showscale=False, hoverinfo="skip", opacity=opacity,
        xgap=0, ygap=0, name="state", showlegend=False,
    )


def _state_legend_traces() -> list[go.Scatter]:
    """Legend-only swatches naming each state (identity is never colour alone)."""
    return [
        go.Scatter(
            x=[None], y=[None], mode="markers", name=STATE_LABELS[s],
            marker=dict(size=10, color=STATE_COLORS[s], symbol="square"),
            hoverinfo="skip", showlegend=True,
        )
        for s in STATE_ORDER
    ]


def _recession_shapes(spans: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[dict]:
    return [
        dict(
            type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
            fillcolor=RECESSION_FILL, opacity=0.45, line_width=0, layer="below",
        )
        for a, b in spans
    ]


# --------------------------------------------------------------------------
# panel 1: overview
# --------------------------------------------------------------------------

def overview_chart(
    frame: pd.DataFrame,
    recessions: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
    burn_in_end: pd.Timestamp | None = None,
    title: str | None = None,
) -> go.Figure:
    """Log-scale price, shaded by state, with recession bars and a state ribbon.

    ``frame`` needs columns: ``close, state, p_up, z, sigma_ann, vol_pct``.
    """
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.88, 0.12],
        vertical_spacing=0.02,
    )

    close = frame["close"].dropna()
    lo, hi = float(close.min()), float(close.max())
    price_range = (lo / 1.25, hi * 1.25)
    fig.add_trace(
        # Kept faint: over a century the state flips often enough that a strong
        # wash would bury the price line it is meant to annotate. The ribbon
        # below carries the same information at full strength for exact reading.
        _state_background(frame.index, frame["state"], opacity=0.16,
                          y_range=price_range),
        row=1, col=1,
    )

    labels = (
        frame["state"].astype("object").map(STATE_LABELS).fillna("not classified")
    )
    custom = np.column_stack(
        [
            labels.to_numpy(),
            frame["p_up"].to_numpy(),
            frame["z"].to_numpy(),
            frame["sigma_ann"].to_numpy(),
            frame["vol_pct"].to_numpy() * 100.0,
        ]
    )
    fig.add_trace(
        Line(
            x=frame.index, y=frame["close"], mode="lines", name="S&P 500 (price index)",
            line=dict(color=SERIES_PRIMARY, width=1.4),
            customdata=custom,
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "Index %{y:,.1f}<br>"
                "State: %{customdata[0]}<br>"
                "P(drift>0) %{customdata[1]:.2f}  (z %{customdata[2]:.2f})<br>"
                "Volatility %{customdata[3]:.1f}% p.a., %{customdata[4]:.0f}th pct"
                "<extra></extra>"
            ),
        ),
        row=1, col=1,
    )
    for trace in _state_legend_traces():
        fig.add_trace(trace, row=1, col=1)

    # The ribbon repeats the background crisply, for reading exact turn dates.
    fig.add_trace(_state_background(frame.index, frame["state"], opacity=1.0),
                  row=2, col=1)

    shapes = _recession_shapes(recessions or [])
    if burn_in_end is not None:
        shapes.append(
            dict(
                type="rect", xref="x", yref="paper", x0=frame.index[0], x1=burn_in_end,
                y0=0, y1=1, fillcolor="#9ca3af", opacity=0.30, line_width=0, layer="below",
            )
        )
    fig.update_layout(shapes=shapes)

    _base_layout(fig, height=520, title=title)
    fig.update_yaxes(type="log", title_text="Index level (log scale)", row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, title_text="state",
                     row=2, col=1, fixedrange=True)
    fig.update_xaxes(title_text="", row=2, col=1)
    fig.update_layout(hovermode="x unified")
    return fig


# --------------------------------------------------------------------------
# panel 2: volatility
# --------------------------------------------------------------------------

def volatility_chart(
    frame: pd.DataFrame,
    vol_threshold_pct: float,
    burn_in_end: pd.Timestamp | None = None,
    markov_label: str = "Markov P(turbulent regime)",
    title: str | None = None,
) -> go.Figure:
    """Annualised sigma (top) and the two 0-1 turbulence measures (bottom).

    ``frame`` needs ``sigma_ann, vol_pct`` and optionally ``p_high_vol``.
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45],
                        vertical_spacing=0.07)

    fig.add_trace(
        Line(
            x=frame.index, y=frame["sigma_ann"], mode="lines",
            name="Volatility (annualised, %)",
            line=dict(color=SERIES_PRIMARY, width=1.2),
            hovertemplate="%{y:.1f}% p.a.<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        Line(
            x=frame.index, y=frame["vol_pct"], mode="lines",
            name="Trailing percentile of volatility",
            line=dict(color=STATE_COLORS["turbulent-down"], width=1.2),
            hovertemplate="%{y:.0%} of its own history<extra></extra>",
        ),
        row=2, col=1,
    )
    if "p_high_vol" in frame and frame["p_high_vol"].notna().any():
        fig.add_trace(
            Line(
                x=frame.index, y=frame["p_high_vol"], mode="lines",
                name=markov_label,
                line=dict(color=STATE_COLORS["calm-down"], width=1.2, dash="dot"),
                hovertemplate="%{y:.0%}<extra></extra>",
            ),
            row=2, col=1,
        )

    shapes = []
    if burn_in_end is not None:
        shapes.append(
            dict(type="rect", xref="x", yref="paper", x0=frame.index[0], x1=burn_in_end,
                 y0=0, y1=1, fillcolor="#9ca3af", opacity=0.30, line_width=0, layer="below")
        )
    fig.update_layout(shapes=shapes)
    fig.add_hline(
        y=float(vol_threshold_pct) / 100.0, row=2, col=1,
        line=dict(color=INK, width=1.2, dash="dash"), layer="above",
        annotation_text=f"turbulent above the {vol_threshold_pct:.0f}th percentile",
        annotation_position="top right",
        annotation_font=dict(size=10, color=INK),
        annotation_bgcolor="rgba(255,255,255,0.88)",
    )

    _base_layout(fig, height=460, title=title)
    fig.update_yaxes(title_text="% p.a.", row=1, col=1)
    fig.update_yaxes(title_text="0-1", range=[0, 1], tickformat=".0%", row=2, col=1)
    return fig


# --------------------------------------------------------------------------
# panel 3: trend
# --------------------------------------------------------------------------

def trend_chart(
    frame: pd.DataFrame,
    burn_in_end: pd.Timestamp | None = None,
    title: str | None = None,
) -> go.Figure:
    """Filtered drift with a +/-2 sd band (top) and P(drift > 0) (bottom).

    ``frame`` needs ``beta_ann, sd_ann, p_up``.
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                        vertical_spacing=0.07)

    hi = frame["beta_ann"] + 2.0 * frame["sd_ann"]
    lo = frame["beta_ann"] - 2.0 * frame["sd_ann"]
    fig.add_trace(
        Line(
            x=frame.index, y=hi, mode="lines", line=dict(width=0),
            name="+/- 2 sd", legendgroup="band", hoverinfo="skip", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        Line(
            x=frame.index, y=lo, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(17,24,39,0.12)",
            name="+/- 2 standard deviations", legendgroup="band",
            hoverinfo="skip", showlegend=True,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        Line(
            x=frame.index, y=frame["beta_ann"], mode="lines",
            name="Filtered drift (annualised, %)",
            line=dict(color=SERIES_PRIMARY, width=1.3),
            hovertemplate="%{y:+.1f}% p.a.<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=0, row=1, col=1, line=dict(color=INK_MUTED, width=1))

    fig.add_trace(
        Line(
            x=frame.index, y=frame["p_up"], mode="lines", name="P(drift > 0)",
            line=dict(color=STATE_COLORS["calm-up"], width=1.2),
            hovertemplate="%{y:.2f}<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.add_hline(
        y=0.5, row=2, col=1, line=dict(color=INK, width=1.2, dash="dash"),
        layer="above",
        annotation_text="trend called up above 0.50", annotation_position="top right",
        annotation_font=dict(size=10, color=INK),
        annotation_bgcolor="rgba(255,255,255,0.88)",
    )

    if burn_in_end is not None:
        fig.update_layout(
            shapes=[dict(type="rect", xref="x", yref="paper", x0=frame.index[0],
                         x1=burn_in_end, y0=0, y1=1, fillcolor="#9ca3af",
                         opacity=0.30, line_width=0, layer="below")]
        )

    _base_layout(fig, height=460, title=title)
    # Scale the drift panel to the sample that is actually used. Burn-in drift
    # estimates swing to several hundred percent annualised while the filter
    # is still finding its feet, and letting them set the range squashes the
    # other ninety years into a flat strip.
    after = frame.loc[frame.index > burn_in_end] if burn_in_end is not None else frame
    band = pd.concat([after["beta_ann"] + 2 * after["sd_ann"],
                      after["beta_ann"] - 2 * after["sd_ann"]]).dropna()
    if len(band):
        bound = float(np.nanmax(np.abs(band))) * 1.1
        fig.update_yaxes(range=[-bound, bound], row=1, col=1)
    fig.update_yaxes(title_text="% p.a.", row=1, col=1)
    fig.update_yaxes(title_text="probability", range=[0, 1], row=2, col=1)
    return fig


# --------------------------------------------------------------------------
# panel 4: state map
# --------------------------------------------------------------------------

def state_map(
    vol_pct: pd.Series,
    p_up: pd.Series,
    vol_threshold_pct: float,
    current: tuple[pd.Timestamp, float, float] | None = None,
    overlay: pd.DataFrame | None = None,
    title: str | None = None,
) -> go.Figure:
    """Density of all classified days over (volatility percentile, P(drift>0)).

    A 2-D histogram rather than 24,000 overlapping dots: with this many days a
    scatter is a solid block and hides where the mass actually is.
    """
    ok = vol_pct.notna() & p_up.notna()
    fig = go.Figure()
    fig.add_trace(
        go.Histogram2d(
            x=vol_pct[ok] * 100.0, y=p_up[ok],
            nbinsx=50, nbinsy=50,
            colorscale=[[i / (len(SEQ_RED) - 1), c] for i, c in enumerate(SEQ_RED)],
            colorbar=dict(title=dict(text="days", font=dict(size=10, color=INK_MUTED)),
                          thickness=10, len=0.7, tickfont=dict(size=10, color=INK_MUTED)),
            hovertemplate="vol pct %{x:.0f}<br>P(drift>0) %{y:.2f}<br>%{z} days<extra></extra>",
            name="all days",
        )
    )

    fig.add_vline(x=float(vol_threshold_pct), line=dict(color=INK, width=1, dash="dash"))
    fig.add_hline(y=0.5, line=dict(color=INK, width=1, dash="dash"))

    for (xa, ya, text, state) in (
        (2, 0.97, "calm · trend up", "calm-up"),
        (98, 0.97, "turbulent · trend up", "turbulent-up"),
        (2, 0.03, "calm · trend down", "calm-down"),
        (98, 0.03, "turbulent · trend down", "turbulent-down"),
    ):
        fig.add_annotation(
            x=xa, y=ya, text=text, showarrow=False,
            xanchor="left" if xa < 50 else "right",
            yanchor="top" if ya > 0.5 else "bottom",
            font=dict(size=10, color=STATE_COLORS[state]),
        )

    if current is not None:
        date, vp, pu = current
        fig.add_trace(
            go.Scatter(
                x=[vp * 100.0], y=[pu], mode="markers+text",
                name=f"today ({date:%d %b %Y})",
                marker=dict(size=13, color=INK, symbol="circle",
                            line=dict(color="white", width=2)),
                text=["today"], textposition="top center",
                textfont=dict(size=10, color=INK),
                hovertemplate=(f"<b>{date:%d %b %Y}</b><br>vol pct %{{x:.0f}}<br>"
                               "P(drift>0) %{y:.2f}<extra></extra>"),
            )
        )

    if overlay is not None and len(overlay):
        fig.add_trace(
            go.Scatter(
                x=overlay["vol_pct"] * 100.0, y=overlay["p_up"], mode="markers",
                name="your decisions",
                marker=dict(size=11, color=STATE_COLORS["calm-down"], symbol="diamond",
                            line=dict(color="white", width=2)),
                text=overlay.get("label"),
                hovertemplate="%{text}<br>vol pct %{x:.0f}<br>P(drift>0) %{y:.2f}<extra></extra>",
            )
        )

    _base_layout(fig, height=460, title=title)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Volatility: trailing percentile", range=[0, 100])
    fig.update_yaxes(title_text="Trend: P(drift > 0)", range=[0, 1])
    return fig


def continuous_heatmap(
    grid: np.ndarray,
    counts: np.ndarray,
    value_label: str,
    title: str | None = None,
    percent: bool = True,
) -> go.Figure:
    """The decile-grid view behind the four hard states (§4.3)."""
    n = grid.shape[0]
    centers = [(i + 0.5) * 100.0 / n for i in range(n)]
    z = grid * 100.0 if percent else grid
    fig = go.Figure(
        go.Heatmap(
            x=centers, y=centers, z=z,
            colorscale=[[i / (len(SEQ_RED) - 1), c] for i, c in enumerate(SEQ_RED)],
            colorbar=dict(title=dict(text=value_label, font=dict(size=10, color=INK_MUTED)),
                          thickness=10, len=0.7, tickfont=dict(size=10, color=INK_MUTED)),
            customdata=counts,
            hovertemplate=(
                "P(drift>0) decile centred %{x:.0f}<br>"
                "vol percentile decile centred %{y:.0f}<br>"
                + value_label + " %{z:.1f}<br>%{customdata} days<extra></extra>"
            ),
            xgap=2, ygap=2,
        )
    )
    _base_layout(fig, height=420, title=title)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="P(drift > 0) decile", range=[0, 100])
    fig.update_yaxes(title_text="Volatility percentile decile", range=[0, 100])
    return fig


# --------------------------------------------------------------------------
# panel 5: what followed each state
# --------------------------------------------------------------------------

def crash_probability_chart(
    table: pd.DataFrame,
    crash_threshold_pct: float,
    horizon_label: str,
    base_row: str = "all days",
    title: str | None = None,
) -> go.Figure:
    """Conditional crash probability per state, with bootstrap intervals.

    The unconditional base rate is drawn as a reference line, because a
    conditional rate without its base rate says nothing.
    """
    cond = table[table["state"] != base_row].copy()
    base = table[table["state"] == base_row]
    base_rate = float(base["crash_rate"].iloc[0]) if len(base) else np.nan

    # Episode counts ride on the tick labels rather than floating inside the
    # bars: they are the real sample size, so they should never be able to
    # collide with a whisker and disappear.
    labels = [
        f"{STATE_LABELS.get(s, s)}<br><span style='font-size:10px'>"
        f"{int(n)} episode{'' if n == 1 else 's'}{' ⚠' if thin else ''}</span>"
        for s, n, thin in zip(cond["state"], cond["n_episodes"], cond["thin"])
    ]
    rates = cond["crash_rate"].to_numpy() * 100.0
    lo = (cond["crash_rate"] - cond["crash_rate_lo"]).to_numpy() * 100.0
    hi = (cond["crash_rate_hi"] - cond["crash_rate"]).to_numpy() * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels, y=rates,
            marker=dict(
                color=[STATE_COLORS[s] for s in cond["state"]],
                line=dict(color=SURFACE, width=2),
            ),
            width=0.62,
            error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo,
                         color=INK, thickness=1.2, width=5),
            name="conditional rate",
            customdata=np.column_stack([
                cond["n_episodes"].to_numpy(),
                cond["n_days"].to_numpy(),
                cond["crash_rate_lo"].to_numpy() * 100.0,
                cond["crash_rate_hi"].to_numpy() * 100.0,
            ]),
            hovertemplate=(
                "<b>%{x}</b><br>P(fall of %{meta}% or more within " + horizon_label +
                ") = %{y:.1f}%<br>90% interval %{customdata[2]:.1f}-%{customdata[3]:.1f}%"
                "<br>%{customdata[0]} distinct episodes, %{customdata[1]:,} days"
                "<extra></extra>"
            ),
            meta=f"{crash_threshold_pct:.0f}",
            text=[f"{r:.1f}%" for r in rates],
            textposition="inside",
            # Anchored at the base of the bar, where the error whiskers never
            # reach — centred text gets a whisker drawn straight through it.
            insidetextanchor="start",
            textfont=dict(size=12, color="white"),
            cliponaxis=False,
        )
    )
    if np.isfinite(base_rate):
        fig.add_hline(
            y=base_rate * 100.0, line=dict(color=INK, width=1.5, dash="dash"),
            layer="above",
            annotation_text=f"base rate, all days: {base_rate * 100:.1f}%",
            annotation_position="top left",
            annotation_font=dict(size=10, color=INK),
            annotation_bgcolor="rgba(255,255,255,0.88)",
        )

    _base_layout(fig, height=420, title=title)
    # Leave headroom so the tallest whisker is not clipped.
    top = float(np.nanmax(cond["crash_rate_hi"].to_numpy() * 100.0))
    fig.update_yaxes(range=[0, max(top * 1.18, base_rate * 100.0 * 1.4)])
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.38)
    fig.update_yaxes(title_text=f"P(fall of {crash_threshold_pct:.0f}%+ within {horizon_label}), %")
    fig.update_xaxes(title_text="")
    return fig


def forward_return_chart(
    table: pd.DataFrame,
    horizon_label: str,
    base_row: str = "all days",
    title: str | None = None,
) -> go.Figure:
    """Median forward return per state with its 10th-90th percentile range."""
    rows = table.copy()
    labels = [
        STATE_LABELS.get(s, "All days (base rate)" if s == base_row else s)
        for s in rows["state"]
    ]
    colors = [STATE_COLORS.get(s, INK) for s in rows["state"]]

    fig = go.Figure()
    for label, color, (_, r) in zip(labels, colors, rows.iterrows()):
        fig.add_trace(
            go.Scatter(
                x=[r["ret_p10_pct"], r["ret_p90_pct"]], y=[label, label],
                mode="lines", line=dict(color=color, width=4),
                opacity=0.35, hoverinfo="skip", showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[r["ret_median_pct"]], y=[label], mode="markers",
                marker=dict(size=12, color=color, line=dict(color=SURFACE, width=2)),
                name=label, showlegend=False,
                hovertemplate=(
                    f"<b>{label}</b><br>median %{{x:+.1f}}%<br>"
                    f"10th pct {r['ret_p10_pct']:+.1f}%, 90th pct {r['ret_p90_pct']:+.1f}%"
                    f"<br>{int(r['n_days']):,} days<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=0, line=dict(color=INK_MUTED, width=1))

    _base_layout(fig, height=360, title=title)
    fig.update_layout(hovermode="closest")
    # Pad the range so the 10th/90th whiskers do not end flush with the frame.
    lo = float(np.nanmin(rows["ret_p10_pct"].to_numpy()))
    hi = float(np.nanmax(rows["ret_p90_pct"].to_numpy()))
    pad = max(1.0, 0.06 * (hi - lo))
    fig.update_xaxes(
        title_text=f"Total return over the next {horizon_label}, %",
        range=[lo - pad, hi + pad],
    )
    fig.update_yaxes(title_text="", autorange="reversed")
    return fig


# --------------------------------------------------------------------------
# panel 7: rule backtest
# --------------------------------------------------------------------------

def equity_chart(
    strat_equity: pd.Series,
    bh_equity: pd.Series,
    strat_dd: pd.Series,
    bh_dd: pd.Series,
    title: str | None = None,
) -> go.Figure:
    """Equity curves on a log scale (top) and drawdown curves (bottom)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.07)
    fig.add_trace(
        Line(x=bh_equity.index, y=bh_equity, mode="lines", name="Buy and hold",
                     line=dict(color=SERIES_SECONDARY, width=1.4),
                     hovertemplate="%{y:,.1f}x<extra>Buy and hold</extra>"),
        row=1, col=1,
    )
    fig.add_trace(
        Line(x=strat_equity.index, y=strat_equity, mode="lines", name="Rule",
                     line=dict(color=STATE_COLORS["calm-up"], width=1.6),
                     hovertemplate="%{y:,.1f}x<extra>Rule</extra>"),
        row=1, col=1,
    )
    fig.add_trace(
        Line(x=bh_dd.index, y=bh_dd * 100.0, mode="lines",
                     name="Buy and hold drawdown", line=dict(color=SERIES_SECONDARY, width=1.2),
                     showlegend=False, hovertemplate="%{y:.1f}%<extra>Buy and hold</extra>"),
        row=2, col=1,
    )
    fig.add_trace(
        Line(x=strat_dd.index, y=strat_dd * 100.0, mode="lines",
                     name="Rule drawdown", line=dict(color=STATE_COLORS["calm-up"], width=1.2),
                     showlegend=False, hovertemplate="%{y:.1f}%<extra>Rule</extra>"),
        row=2, col=1,
    )
    _base_layout(fig, height=480, title=title)
    fig.update_yaxes(type="log", title_text="Growth of 1 (log scale)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown, %", row=2, col=1)
    return fig


def robustness_heatmap(
    grid: pd.DataFrame,
    value_col: str,
    memory_order: list[str],
    title: str | None = None,
    diverging: bool = True,
) -> go.Figure:
    """The whole N x vol-threshold surface for one metric (CLAUDE.md §8).

    Shown in full and on a diverging scale centred at zero, so "better than
    buy-and-hold" and "worse" are read off directly rather than inferred from
    the best cell.
    """
    pivot = grid.pivot(index="vol_threshold_pct", columns="trend_memory", values=value_col)
    pivot = pivot[[c for c in memory_order if c in pivot.columns]]
    z = pivot.to_numpy(dtype="float64")

    if diverging:
        bound = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
        colorscale = [[i / (len(DIVERGING) - 1), c] for i, c in enumerate(DIVERGING)]
        zmin, zmax = -bound, bound
    else:
        colorscale = [[i / (len(SEQ_RED) - 1), c] for i, c in enumerate(SEQ_RED)]
        zmin, zmax = float(np.nanmin(z)), float(np.nanmax(z))

    fig = go.Figure(
        go.Heatmap(
            x=[str(c) for c in pivot.columns],
            y=[f"{int(v)}th" for v in pivot.index],
            z=z, colorscale=colorscale, zmin=zmin, zmax=zmax,
            colorbar=dict(title=dict(text=value_col, font=dict(size=10, color=INK_MUTED)),
                          thickness=10, len=0.75, tickfont=dict(size=10, color=INK_MUTED)),
            text=[[f"{v:+.1f}" if np.isfinite(v) else "" for v in row] for row in z],
            texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate=("trend memory %{x}<br>vol threshold %{y}<br>"
                           + value_col + " %{z:+.2f}<extra></extra>"),
            xgap=2, ygap=2,
        )
    )
    _base_layout(fig, height=320, title=title)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Trend memory N", showgrid=False)
    fig.update_yaxes(title_text="Volatility threshold", showgrid=False)
    return fig


def switch_cost_chart(switches: pd.DataFrame, title: str | None = None) -> go.Figure:
    """What the market did in the 20 trading days after each exit and re-entry."""
    fig = go.Figure()
    for direction, color in (("exit", STATE_COLORS["turbulent-down"]),
                             ("re-entry", STATE_COLORS["calm-up"])):
        sub = switches[switches["direction"] == direction]
        if not len(sub):
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["date"], y=sub["market_next20_pct"], mode="markers",
                name=f"after an {direction}" if direction == "exit" else f"after a {direction}",
                marker=dict(size=8, color=color, line=dict(color=SURFACE, width=1.5),
                            symbol="circle" if direction == "exit" else "diamond"),
                hovertemplate=("%{x|%d %b %Y}<br>market over the next 20 days "
                               "%{y:+.1f}%<extra></extra>"),
            )
        )
    fig.add_hline(y=0, line=dict(color=INK_MUTED, width=1))
    _base_layout(fig, height=330, title=title)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Market return over the next 20 trading days, %")
    fig.update_xaxes(title_text="")
    return fig


# --------------------------------------------------------------------------
# panel 6 helper: a drawdown-depth dot chart
# --------------------------------------------------------------------------

def drawdown_chart(
    episodes: pd.DataFrame, close: pd.Series, title: str | None = None
) -> go.Figure:
    """Running drawdown from the all-time high, with >=20% episodes marked."""
    peak = close.cummax()
    dd = (close / peak - 1.0) * 100.0
    fig = go.Figure()
    fig.add_trace(
        Line(
            x=dd.index, y=dd, mode="lines", name="Drawdown from the prior high",
            line=dict(color=SERIES_PRIMARY, width=1.1),
            fill="tozeroy", fillcolor="rgba(165,52,42,0.12)",
            hovertemplate="%{y:.1f}%<extra></extra>",
        )
    )
    if len(episodes):
        fig.add_trace(
            go.Scatter(
                x=episodes["trough_date"], y=episodes["depth"] * 100.0, mode="markers",
                name="Episode trough",
                marker=dict(size=8, color=STATE_COLORS["turbulent-down"],
                            line=dict(color=SURFACE, width=1.5)),
                customdata=np.column_stack([
                    episodes["peak_date"].dt.strftime("%d %b %Y").to_numpy(),
                    episodes["days_to_trough"].to_numpy(),
                ]),
                hovertemplate=("trough %{x|%d %b %Y}, %{y:.1f}%<br>"
                               "peak %{customdata[0]}, %{customdata[1]:,} trading days down"
                               "<extra></extra>"),
            )
        )
    _base_layout(fig, height=340, title=title)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Drawdown, %")
    return fig
