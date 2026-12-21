"""Plotly figures for the dashboard. Each takes data from data.py and returns a figure."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.app.data import attacking_right, clock
from src.pitch.template import LENGTH, WIDTH, pitch_polylines

# Colour-blind safe on the dark background. Kit colours aren't used for data: two kits
# can look alike, or vanish against the page.
TEAM_COLOURS = {"A": "#338ced", "B": "#e76624"}
SURFACE, TEXT, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#383838"
NEUTRAL, FAILED = "#8a8a8a", "#dc3c3d"

EVENT_NAMES = {
    "pass": "Pass", "cross": "Cross", "throw_in": "Throw-in", "interception": "Interception",
    "tackle": "Tackle", "final_third_entry": "Final third entry",
}


def _layout(fig: go.Figure, height: int, **extra) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=13), hoverlabel=dict(bgcolor="#262626", font_color=TEXT),
        legend=dict(orientation="h", traceorder="normal", yanchor="bottom", y=1.02, x=0, font_color=TEXT), **extra)
    return fig


def possession_chart(table: pd.DataFrame, seconds: float) -> go.Figure:
    fig = go.Figure()
    for column, name, colour in (("A", "Team A", TEAM_COLOURS["A"]), ("B", "Team B", TEAM_COLOURS["B"]),
                                 ("nobody", "Nobody", GRID)):
        fig.add_bar(x=table.start + seconds / 2, y=table[column], width=seconds, name=name,
                    marker=dict(color=colour, line=dict(color=SURFACE, width=2)),
                    customdata=[f"{clock(s)} to {clock(s + seconds)}" for s in table.start],
                    hovertemplate="%{customdata}<br>" + name + ": %{y:.0f}%<extra></extra>")
    _layout(fig, 240, barmode="stack")
    ticks = _time_ticks(table.start.min(), table.start.max() + seconds)
    fig.update_xaxes(tickvals=ticks, ticktext=[clock(t) for t in ticks], showgrid=False, color=MUTED)
    fig.update_yaxes(range=[0, 100], tickvals=[0, 50, 100], ticksuffix="%", gridcolor=GRID, color=MUTED)
    return fig


def _time_ticks(start: float, end: float) -> list[float]:
    span = max(1.0, end - start)
    step = next((s for s in (5, 10, 15, 30, 60, 120, 300, 600, 900) if span / s <= 8), 1800)
    first = int(-(-start // step) * step)
    return list(range(first, int(end) + 1, step))


def event_timeline(events: pd.DataFrame) -> go.Figure:
    """One row per kind of event. Team A sits just above the row's line and Team B just below."""
    kinds = [k for k in EVENT_NAMES if (events.type == k).any()][::-1]
    fig = go.Figure()
    for team, offset in (("A", 0.16), ("B", -0.16)):
        e = events[events.team == team]
        failed = e.complete == "no"
        fig.add_scatter(
            x=e.time_s, y=[kinds.index(k) + offset for k in e.type], mode="markers", name=f"Team {team}",
            marker=dict(size=11, color=TEAM_COLOURS[team], line=dict(color=TEAM_COLOURS[team], width=2),
                        symbol=["circle-open" if f else "circle" for f in failed]),
            customdata=[f"{EVENT_NAMES[k]}{' (failed)' if f else ''}, {clock(t)}"
                        for k, f, t in zip(e.type, failed, e.time_s)],
            hovertemplate="%{customdata}<br>Team " + team + "<extra></extra>")
    _layout(fig, 90 + 46 * max(1, len(kinds)))
    if len(events):
        ticks = _time_ticks(events.time_s.min(), events.time_s.max())
        fig.update_xaxes(tickvals=ticks, ticktext=[clock(t) for t in ticks])
    fig.update_xaxes(showgrid=False, zeroline=False, color=MUTED)
    fig.update_yaxes(tickvals=list(range(len(kinds))), ticktext=[EVENT_NAMES[k] for k in kinds],
                     range=[-0.6, max(0, len(kinds) - 1) + 0.6], gridcolor=GRID, zeroline=False, color=TEXT)
    return fig


def _pitch(height: int) -> go.Figure:
    fig = go.Figure()
    for line in pitch_polylines():
        fig.add_scatter(x=line[:, 0], y=line[:, 1], mode="lines", line=dict(color="#5a5a5a", width=1),
                        hoverinfo="skip", showlegend=False)
    _layout(fig, height)
    fig.update_xaxes(range=[-2, LENGTH + 2], visible=False, constrain="domain")
    # y runs down the page from the far touchline, as the camera sees it.
    fig.update_yaxes(range=[WIDTH + 2, -2], visible=False, scaleanchor="x", constrain="domain")
    return fig


def pass_map(events: pd.DataFrame, team: str) -> go.Figure:
    """Passes and crosses by one team, which attacks to the right."""
    fig = _pitch(330)
    e = attacking_right(events[(events.team == team) & events.type.isin(["pass", "cross"])])
    e = e.dropna(subset=["end_x_m", "end_y_m"])
    cross, failed, forward = e.type == "cross", e.complete == "no", e.progressive == "yes"
    styles = (
        ("Completed", ~cross & ~failed & ~forward, NEUTRAL, "solid", 2),
        ("Progressive", ~cross & ~failed & forward, TEAM_COLOURS[team], "solid", 3),
        ("Failed", ~cross & failed, FAILED, "dot", 2),
        ("Cross", cross, "#d28e05", "dash", 2),
    )
    for name, rows, colour, dash, width in styles:
        xs, ys, labels = [], [], []
        for p in e[rows].itertuples():
            label = f"{name}, {clock(p.time_s)}<br>{p.length_m:.0f} m, player {p.player:.0f}"
            if p.to_player == p.to_player:              # not NaN
                label += f" to {p.to_player:.0f}"
            xs += [p.x_m, p.end_x_m, None]
            ys += [p.y_m, p.end_y_m, None]
            labels += [label, label, ""]
        if not xs:
            continue
        end = "circle-open" if name == "Failed" else "arrow"
        fig.add_scatter(
            x=xs, y=ys, mode="lines+markers", name=name, line=dict(color=colour, width=width, dash=dash),
            marker=dict(color=colour, size=[7, 12, 0] * (len(xs) // 3), angleref="previous",
                        symbol=["circle", end, "circle"] * (len(xs) // 3), opacity=1),
            customdata=labels, hovertemplate="%{customdata}<extra></extra>")
    return fig


def entries_chart(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for team in table.columns:
        fig.add_bar(x=[c.capitalize() for c in table.index], y=table[team], name=f"Team {team}",
                    text=table[team], textposition="outside", textfont_color=TEXT, cliponaxis=False,
                    marker=dict(color=TEAM_COLOURS[team], cornerradius=4),
                    hovertemplate="%{x}: %{y}<extra>Team " + team + "</extra>")
    _layout(fig, 260, barmode="group", bargap=0.45, bargroupgap=0.08)
    fig.update_xaxes(color=TEXT)
    fig.update_yaxes(visible=False, range=[0, max(1, table.to_numpy().max()) * 1.2])
    return fig
