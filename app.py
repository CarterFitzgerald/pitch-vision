"""
Interactive dashboard for analysed clips.

    streamlit run app.py

Reads the files that dashboard.py writes to output/<video name>/, so it needs no models
or GPU. Set PITCH_VISION_OUTPUT to read them from another folder.
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.app import charts
from src.app.data import (TEAMS, clock, corridor_entries, kit_colour, list_matches, load_match,
                          possession_over_time, team_figures, zipped)

OUTPUT = Path(os.environ.get("PITCH_VISION_OUTPUT", "output"))
REPLAY_LEAD = 2             # seconds of video shown before a chosen event

FIGURES = (                 # key, label, how to write it
    ("possession", "Possession", "{:.0f}%"),
    ("passes", "Passes attempted", "{:.0f}"),
    ("completed", "Passes completed", "{:.0f}"),
    ("accuracy", "Pass accuracy", "{:.0f}%"),
    ("progressive", "Progressive passes", "{:.0f}"),
    ("crosses", "Crosses", "{:.0f}"),
    ("entries", "Final third entries", "{:.0f}"),
    ("interceptions", "Interceptions", "{:.0f}"),
    ("tackles", "Tackles", "{:.0f}"),
    ("metres_per_minute", "Metres run per player per minute", "{:.0f}"),
    ("high_speed_share", "Distance run at high speed", "{:.0f}%"),
)


@st.cache_data(show_spinner="Loading match...")
def read(output: str, name: str, changed: float):
    """changed: when the files were written, so a new analysis isn't hidden by the cache."""
    return load_match(Path(output), name)


def planned(title: str, text: str) -> None:
    """A card for a feature that isn't built yet. It never shows invented data."""
    with st.container(border=True):
        st.badge("Planned", color="gray")
        st.markdown(f"**{title}**")
        st.caption(text)


def chart(figure, key: str) -> None:
    st.plotly_chart(figure, width="stretch", key=key, config={"displayModeBar": False})


def team_label(match, team: str) -> str:
    return (f"<span style='display:inline-block;width:12px;height:12px;border-radius:50%;"
            f"background:{charts.TEAM_COLOURS[team]};margin-right:6px'></span><b>Team {team}</b> "
            f"<span style='color:{charts.MUTED}'>kit</span> "
            f"<span style='display:inline-block;width:22px;height:12px;border-radius:3px;"
            f"border:1px solid #666;background:{kit_colour(match, team)}'></span>")


def event_table(events: pd.DataFrame) -> pd.DataFrame:
    names = events.type.map(charts.EVENT_NAMES)
    names = names.where(events.complete != "no", names + " (failed)")
    names = names.where(events.progressive != "yes", "Progressive pass")
    detail = events.corridor.str.capitalize().where(
        events.corridor != "", events.length_m.map(lambda m: "" if pd.isna(m) else f"{m:.0f} m"))
    return pd.DataFrame({"Time": events.time_s.map(clock), "Event": names, "Team": events.team,
                         "Player": events.player.astype("Int64"), "Detail": detail})


def match_tab(match, view) -> None:
    left, right = st.columns([3, 2])
    with right:
        st.subheader("Events")
        st.caption("Tick a row to replay it.")
        # The key changes with the filter, so a tick never points at a different event.
        span = "all" if view.events.empty else f"{view.events.index[0]}_{view.events.index[-1]}"
        chosen = st.dataframe(event_table(view.events), hide_index=True, height=420, width="stretch",
                              on_select="rerun", selection_mode="single-row",
                              key=f"events_{match.name}_{span}_{len(view.events)}").selection.rows
    with left:
        st.subheader("Video")
        if match.video is None:
            st.info(f"No video yet. Run `python dashboard.py --video data/video/{match.name}.mp4` "
                    "without `--no-video` to make one.")
        else:
            start = max(0, int(view.events.iloc[chosen[0]].time_s) - REPLAY_LEAD) if chosen else 0
            st.video(str(match.video), start_time=start, autoplay=bool(chosen), muted=True)

    st.subheader("Team comparison")
    figures = {t: team_figures(view, t) for t in TEAMS}
    for column, team in zip(st.columns(2), TEAMS):
        column.markdown(team_label(match, team), unsafe_allow_html=True)
        for tile, key in zip(column.columns(4), ("possession", "passes", "accuracy", "progressive")):
            _, label, form = next(f for f in FIGURES if f[0] == key)
            value = figures[team][key]
            tile.metric(label.replace("Passes attempted", "Passes").replace(" passes", ""),
                        "-" if value is None else form.format(value))
    with st.expander("All figures"):
        st.dataframe(pd.DataFrame(
            [[label] + ["-" if figures[t][key] is None else form.format(figures[t][key]) for t in TEAMS]
             for key, label, form in FIGURES], columns=["", "Team A", "Team B"]),
            hide_index=True, width="stretch")

    st.subheader("Possession over time")
    length = view.possession.time_s.max() - view.possession.time_s.min() if len(view.possession) else 0
    seconds = next((s for s in (5, 10, 15, 30, 60, 300) if length / s <= 24), 600)
    chart(charts.possession_chart(possession_over_time(view, seconds), seconds), "possession")
    st.subheader("Event timeline")
    if view.events.empty:
        st.info("No events in this part of the clip.")
    else:
        chart(charts.event_timeline(view.events), "timeline")
        st.caption("Hollow markers are failed passes.")


def passing_tab(match, view) -> None:
    st.caption("Both teams attack to the right. Counted the way Opta does: through balls, goal kicks and "
               "free kicks are passes, while crosses and throw-ins are counted separately.")
    for column, team in zip(st.columns(2), TEAMS):
        with column:
            f = team_figures(view, team)
            st.markdown(team_label(match, team), unsafe_allow_html=True)
            st.write(f"{f['completed']} of {f['passes']} passes completed, {f['progressive']} progressive")
            chart(charts.pass_map(view.events, team), f"pass_map_{team}")
    left, right = st.columns(2)
    with left:
        st.subheader("Final third entries")
        st.caption("Where each team brought the ball into the attacking third, from its own point of view.")
        chart(charts.entries_chart(corridor_entries(view)), "entries")
    with right:
        planned("Passing network", "Who passes to whom, and how often, drawn at each player's average "
                "position. Needs steadier player numbers first.")
        planned("Expected threat (xT)", "How much each pass or run raised the chance of scoring.")


def players_tab(match) -> None:
    st.caption("Whole clip; the time filter doesn't apply here. A player who leaves the picture can come "
               "back under a new number, so one person may have several rows.")
    p = match.players[match.players.role != "referee"]
    team = st.segmented_control("Team", ["Both", *TEAMS], default="Both", key="player_team")
    if team in TEAMS:
        p = p[p.team == team]
    p = p.sort_values("distance_m", ascending=False)
    st.dataframe(
        p[["player", "team", "role", "seconds_measured", "distance_m", "metres_per_minute",
           "high_speed_distance_m", "top_speed_m_s", "sprints"]].assign(
               top_speed_m_s=p.top_speed_m_s * 3.6),
        hide_index=True, width="stretch",
        column_config={
            "player": "Player", "team": "Team", "role": "Role",
            "seconds_measured": st.column_config.NumberColumn("Time tracked", format="%.0f s"),
            "distance_m": st.column_config.NumberColumn("Distance", format="%.0f m"),
            "metres_per_minute": st.column_config.NumberColumn("Per minute", format="%.0f m"),
            "high_speed_distance_m": st.column_config.NumberColumn("At high speed", format="%.0f m"),
            "top_speed_m_s": st.column_config.NumberColumn("Top speed", format="%.1f km/h"),
            "sprints": "Sprints"})
    planned("Player comparison", "Two players side by side: passing, running, heatmap and touches.")


def tactics_tab() -> None:
    st.caption("The next stage of the project. These cards fill in as each part is built.")
    cards = (
        ("Territory over time", "Which team controls which parts of the pitch, minute by minute."),
        ("Pressure map", "Where each team closes down the player on the ball."),
        ("Formation timeline", "Each team's formation, and when it changes."),
        ("Tactical shape", "Width, depth and compactness, with and without the ball."),
    )
    for column, card in zip(st.columns(2) * 2, cards):
        with column:
            planned(*card)


def export_tab(match) -> None:
    st.subheader("Data files")
    st.caption("Everything for this clip: tracks, ball, possession, events, players, summary and pass map.")
    st.download_button("Download all as ZIP", zipped(match.folder), f"{match.name}.zip", "application/zip")
    left, right = st.columns(2)
    with left:
        planned("PDF report", "A printable match report with the main figures and maps.")
        planned("Upload a clip", "Pick a video here and start the analysis from the browser. For now, use "
                "dashboard.py.")
    with right:
        planned("Confidence indicators", "How sure the program is about each event, so weak ones can be "
                "checked by eye.")
        planned("Full matches", "Analysing 90 minutes at once. This is the last stage of the project.")


def main() -> None:
    st.set_page_config(page_title="Pitch Vision", layout="wide")
    names = list_matches(OUTPUT)
    st.sidebar.title("Pitch Vision")
    if not names:
        st.title("Pitch Vision")
        st.info("No analysed clips yet. Analyse one first, then reload this page:")
        st.code("python dashboard.py --video data/video/match.mp4", language="bash")
        return
    name = st.sidebar.selectbox("Match", names)
    match = read(str(OUTPUT), name, (OUTPUT / name / "summary.json").stat().st_mtime)
    end = max(1, int(match.duration + 0.99))
    start, stop = st.sidebar.slider("Part of the clip (seconds)", 0, end, (0, end), key=f"time_{name}")
    st.sidebar.caption(f"{clock(start)} to {clock(stop)} of {clock(match.duration)}")
    st.sidebar.caption("Figures are automatic estimates from video. Team A defends the left goal.")
    view = match.between(start, stop)

    st.title(name)
    tabs = st.tabs(["Match", "Passing", "Players", "Tactics", "Export"])
    with tabs[0]:
        match_tab(match, view)
    with tabs[1]:
        passing_tab(match, view)
    with tabs[2]:
        players_tab(match)
    with tabs[3]:
        tactics_tab()
    with tabs[4]:
        export_tab(match)


main()
