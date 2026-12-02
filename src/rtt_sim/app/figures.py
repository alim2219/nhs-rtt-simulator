"""Plotly figures for the app. Pure functions: data in, figure out.

Design rules (from the project's data-viz checklist): one y-axis per panel,
stacked panels on a shared time axis instead of a dual axis; neutral ink for
published history and the only colour for "your scenario"; thin 2px lines;
solid hairline grids; selective direct labels; unified hover.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Light theme tokens (reference palette).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"  # categorical slot 1: your scenario
ORANGE = "#eb6834"  # categorical slot 2
BAND = "rgba(42,120,214,0.14)"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

HISTORY_START = pd.Timestamp("2014-01-31")


def _base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 64, "r": 110, "t": 56, "b": 72},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "color": INK_2, "size": 13},
        hovermode="x unified",
        hoverlabel={"bgcolor": "#ffffff", "font": {"family": FONT, "color": INK}},
        legend={"orientation": "h", "yanchor": "top", "y": -0.07, "x": 0, "font": {"color": INK_2}},
        uirevision="keep",
    )
    fig.update_xaxes(
        showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, tickfont={"color": MUTED}
    )
    fig.update_yaxes(
        gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=AXIS, tickfont={"color": MUTED}
    )
    return fig


def _line(
    x,
    y,
    name,
    color,
    width=2.0,
    dash="solid",
    opacity=1.0,
    show=True,
    hover="%{y}",
    meta=None,
    legendgroup=None,
) -> go.Scatter:
    # Plain lists, not numpy arrays: Plotly 6 would otherwise send arrays to the browser as
    # base64 blobs, which the Play animation cannot slice.
    x = [pd.Timestamp(v).isoformat() for v in x]
    y = [None if v is None or not np.isfinite(v) else float(v) for v in np.asarray(y, float)]
    return go.Scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        showlegend=show,
        line={"color": color, "width": width, "dash": dash},
        opacity=opacity,
        hovertemplate=hover + "<extra>" + name + "</extra>",
        meta=meta,
        legendgroup=legendgroup or name,
    )


def projection_figure(
    history: pd.DataFrame,
    scenario: pd.DataFrame,
    status_quo: pd.DataFrame | None,
    ghost: pd.DataFrame | None,
    band: Any,
    target_share: float,
    target_date: pd.Timestamp,
    checkpoint_share: float,
    checkpoint_date: pd.Timestamp,
    titles: tuple[str, str],
) -> go.Figure:
    """The main chart: 18-week share above, waiting list below.

    Traces carrying ``meta="projection"`` are revealed month by month by the
    app's Play animation; everything else is static context.

    Args:
        history: Published monthly figures (``within_18w_share``, ``waiting_list``).
        scenario: The player's projection (same columns, indexed by month end).
        status_quo: Status quo projection, drawn as a recessive reference.
        ghost: The previous run, drawn faintly for comparison.
        band: Optional 80% range (an ``uncertainty.Range``) around the scenario.
        target_share: The standard (0.92).
        target_date: Its deadline.
        checkpoint_share: Interim target (0.70).
        checkpoint_date: Its deadline.
        titles: Finding-style titles for the two panels.

    Returns:
        A Plotly figure.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.56, 0.44],
        subplot_titles=titles,
    )
    h = history.loc[history.index >= HISTORY_START]
    pct = "%{y:.1f}%"
    mil = "%{y:.2f} million"

    if band is not None:
        for row, lo, hi, scale, show in (
            (1, band.share_lo, band.share_hi, 100.0, True),
            (2, band.list_lo, band.list_hi, 1e-6, False),
        ):
            xs = [pd.Timestamp(v).isoformat() for v in list(hi.index) + list(lo.index[::-1])]
            ys = [float(v) * scale for v in list(hi.to_numpy()) + list(lo.to_numpy()[::-1])]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    fill="toself",
                    fillcolor=BAND,
                    line={"width": 0},
                    name="80% range (past forecast errors)",
                    legendgroup="band",
                    showlegend=show,
                    hoverinfo="skip",
                    meta="projection",
                ),
                row=row,
                col=1,
            )
    fig.add_trace(
        _line(h.index, 100 * h["within_18w_share"], "Published figures", INK_2, hover=pct),
        row=1,
        col=1,
    )
    fig.add_trace(
        _line(h.index, h["waiting_list"] / 1e6, "Published figures", INK_2, show=False, hover=mil),
        row=2,
        col=1,
    )
    if status_quo is not None:
        fig.add_trace(
            _line(
                status_quo.index,
                100 * status_quo["within_18w_share"],
                "Status quo",
                MUTED,
                width=1.5,
                hover=pct,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            _line(
                status_quo.index,
                status_quo["waiting_list"] / 1e6,
                "Status quo",
                MUTED,
                width=1.5,
                show=False,
                hover=mil,
            ),
            row=2,
            col=1,
        )
    if ghost is not None:
        fig.add_trace(
            _line(
                ghost.index,
                100 * ghost["within_18w_share"],
                "Previous run",
                BLUE,
                width=1.5,
                opacity=0.35,
                hover=pct,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            _line(
                ghost.index,
                ghost["waiting_list"] / 1e6,
                "Previous run",
                BLUE,
                width=1.5,
                opacity=0.35,
                show=False,
                hover=mil,
            ),
            row=2,
            col=1,
        )
    # Join the scenario to the last published month so the line is continuous.
    last = h.iloc[[-1]][["within_18w_share", "waiting_list"]]
    s = pd.concat([last, scenario[["within_18w_share", "waiting_list"]]])
    fig.add_trace(
        _line(
            s.index,
            100 * s["within_18w_share"],
            "Your scenario",
            BLUE,
            hover=pct,
            meta="projection",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        _line(
            s.index,
            s["waiting_list"] / 1e6,
            "Your scenario",
            BLUE,
            show=False,
            hover=mil,
            meta="projection",
        ),
        row=2,
        col=1,
    )

    # Targets and markers.
    x0, x1 = HISTORY_START, scenario.index.max()
    fig.add_shape(
        type="line",
        x0=x0,
        x1=x1,
        y0=100 * target_share,
        y1=100 * target_share,
        line={"color": INK, "width": 1, "dash": "dash"},
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=x1,
        y=100 * target_share,
        text=f"Standard: {target_share:.0%}",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font={"color": INK},
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[checkpoint_date],
            y=[100 * checkpoint_share],
            mode="markers",
            marker={"size": 9, "color": SURFACE, "line": {"color": INK, "width": 2}},
            name=f"Interim target ({checkpoint_share:.0%}, March 2027)",
            hovertemplate=f"Interim target {checkpoint_share:.0%}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    today = h.index.max()
    for row in (1, 2):
        fig.add_vline(x=today, line={"color": AXIS, "width": 1}, row=row, col=1)
        fig.add_vline(
            x=target_date, line={"color": INK, "width": 1, "dash": "dash"}, row=row, col=1
        )
    fig.add_annotation(
        x=today,
        y=1.0,
        yref="y domain",
        text="Latest data",
        showarrow=False,
        xanchor="right",
        xshift=-4,
        yanchor="top",
        font={"color": MUTED, "size": 11},
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=target_date,
        y=1.0,
        yref="y domain",
        text="Deadline",
        showarrow=False,
        xanchor="left",
        xshift=4,
        yanchor="top",
        font={"color": INK, "size": 11},
        row=1,
        col=1,
    )

    # Direct labels at the deadline and the end of the scenario.
    for when in (target_date, scenario.index.max()):
        if when in scenario.index:
            v = scenario.loc[when]
            fig.add_annotation(
                x=when,
                y=100 * v["within_18w_share"],
                text=f"<b>{v['within_18w_share']:.0%}</b>",
                showarrow=False,
                yshift=12,
                font={"color": INK},
                row=1,
                col=1,
            )
            fig.add_annotation(
                x=when,
                y=v["waiting_list"] / 1e6,
                text=f"<b>{v['waiting_list'] / 1e6:.1f}m</b>",
                showarrow=False,
                yshift=12,
                font={"color": INK},
                row=2,
                col=1,
            )

    peak = float(np.nanmax(s["waiting_list"]))
    if band is not None:
        peak = max(peak, float(band.list_hi.max()))
    top = max(10.0, peak / 1e6 * 1.1)
    fig.update_yaxes(range=[40, 100], ticksuffix="%", row=1, col=1)
    fig.update_yaxes(range=[0, top], ticksuffix="m", row=2, col=1)
    fig.update_xaxes(range=[HISTORY_START, x1 + pd.Timedelta(days=20)])
    fig.update_annotations(
        selector={"text": titles[0]}, font={"color": INK, "size": 15}, x=0, xanchor="left"
    )
    fig.update_annotations(
        selector={"text": titles[1]}, font={"color": INK, "size": 15}, x=0, xanchor="left"
    )
    return _base_layout(fig, 620)


def backtest_figure(tables: pd.DataFrame, origins: list[str]) -> go.Figure:
    """Small multiples: actual against model for each backtest origin.

    Args:
        tables: Backtest rows with ``origin``, ``month_end`` and the comparison columns.
        origins: Origins to show, left to right.

    Returns:
        A Plotly figure with the 18-week share on top and the list below.
    """
    labels = {o: pd.Timestamp(o).strftime("From %B %Y") for o in origins}
    fig = make_subplots(
        rows=2,
        cols=len(origins),
        shared_yaxes=False,
        subplot_titles=[labels[o] for o in origins],
        vertical_spacing=0.14,
        horizontal_spacing=0.06,
    )
    for c, origin in enumerate(origins, start=1):
        t = tables[tables["origin"] == origin].set_index("month_end")
        first = c == 1
        rows = (
            (1, "actual_p18", "Actual", INK_2, "solid", 100, "%{y:.1f}%"),
            (1, "mechanism_p18", "Model fed actual flows", BLUE, "solid", 100, "%{y:.1f}%"),
            (1, "forecast_p18", "Model forecast", ORANGE, "solid", 100, "%{y:.1f}%"),
            (1, "trend_p18", "Straight-line trend", MUTED, "dot", 100, "%{y:.1f}%"),
            (2, "actual_list", "Actual", INK_2, "solid", 1e-6, "%{y:.2f}m"),
            (2, "forecast_list", "Model forecast", ORANGE, "solid", 1e-6, "%{y:.2f}m"),
            (2, "trend_list", "Straight-line trend", MUTED, "dot", 1e-6, "%{y:.2f}m"),
        )
        for row, col, name, color, dash, scale, hover in rows:
            fig.add_trace(
                _line(
                    t.index,
                    t[col] * scale,
                    name,
                    color,
                    dash=dash,
                    show=first and row == 1,
                    hover=hover,
                ),
                row=row,
                col=c,
            )
        fig.update_yaxes(ticksuffix="%", row=1, col=c)
        fig.update_yaxes(ticksuffix="m", row=2, col=c)
    fig.update_annotations(font={"color": INK, "size": 14})
    return _base_layout(fig, 520).update_layout(margin={"r": 24})
