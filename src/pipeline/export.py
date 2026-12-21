"""
Writes an analysed clip as plain files, for spreadsheets, notebooks and later tools:

tracks.csv      one row per person per frame: smoothed position and speed
ball.csv        one row per frame: ball position, and whether it was seen or estimated
possession.csv  one row per frame: team in possession and the player on the ball
events.csv      passes, crosses, throw-ins, interceptions, tackles and entries into the final third
pass_map.png    each team's passes drawn on the pitch, attacking to the right
players.csv     one row per tracked person: time seen, distance, speed, sprints
summary.json    the clip, kit colours, possession share, team running and passing figures

Positions are metres on a 105 x 68 m pitch, origin at the corner on the far
touchline and left goal line. Team A defends the left goal. A player who drops out
of view and can't be recognised again starts a new row in players.csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.analytics.events import CROSS, PASS, THROW_IN, team_stats
from src.analytics.movement import Track, summarise, track_people
from src.analytics.possession_tracker import possession_share
from src.pipeline.analyse import MatchAnalysis
from src.render.pass_map import save_pass_map
from src.tracking.identity import REFEREE

TEAM_NAMES = {0: "A", 1: "B", -1: ""}


def _number(value, digits: int = 2):
    return "" if value is None or np.isnan(value) else round(float(value), digits)


def _number_or_none(value, digits: int = 1):
    return None if value is None else round(float(value), digits)


def _write(path: Path, header: list[str], rows) -> None:
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def export(analysis: MatchAnalysis, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    a, fps = analysis, analysis.fps
    tracks: dict[int, Track] = track_people(a.players, a.records, fps)
    people = {p.id: p for p in a.players}

    rows = []
    for pid, t in tracks.items():
        p = people[pid]
        for f, (x, y), v in zip(t.frames, t.xy, t.speed):
            if not np.isnan(x):
                rows.append((int(f), round(f / fps, 3), pid, TEAM_NAMES[p.team], p.role,
                             round(float(x), 2), round(float(y), 2), _number(v)))
    rows.sort()
    _write(folder / "tracks.csv",
           ["frame", "time_s", "player", "team", "role", "x_m", "y_m", "speed_m_s"], rows)

    _write(folder / "ball.csv", ["frame", "time_s", "x_m", "y_m", "image_x", "image_y", "status"],
           [(f, round(f / fps, 3), *(b.pitch.round(2).tolist() + b.image.round(1).tolist() + [b.status]
                                    if b else ["", "", "", "", "unknown"]))
            for f, b in enumerate(a.ball)])

    _write(folder / "possession.csv", ["frame", "time_s", "team", "player"],
           [(f, round(f / fps, 3), TEAM_NAMES[p.team], "" if p.player is None else p.player)
            for f, p in enumerate(a.possession)])

    def point(xy):
        return ("", "") if xy is None else (round(float(xy[0]), 1), round(float(xy[1]), 1))

    def yes_no(value):
        return "" if value is None else "yes" if value else "no"

    _write(folder / "events.csv",
           ["type", "frame", "time_s", "end_time_s", "team", "player", "to_player", "complete",
            "x_m", "y_m", "end_x_m", "end_y_m", "length_m", "progressive", "corridor", "method"],
           [(e.type, e.frame, round(e.frame / fps, 2),
             "" if e.end_frame is None else round(e.end_frame / fps, 2),
             TEAM_NAMES[e.team], e.player, "" if e.receiver is None else e.receiver,
             yes_no(e.complete), *point(e.start), *point(e.end),
             _number(e.length, 1) if e.type in (PASS, CROSS, THROW_IN) else "",
             yes_no(e.progressive) if e.type == PASS else "", e.corridor, e.method)
            for e in a.events])
    save_pass_map(a, folder / "pass_map.png")

    stats = {pid: summarise(t, fps) for pid, t in tracks.items()}
    _write(folder / "players.csv",
           ["player", "team", "role", "first_seen_s", "last_seen_s", "seconds_measured",
            "distance_m", "metres_per_minute", "high_speed_distance_m", "top_speed_m_s", "sprints"],
           [(p.id, TEAM_NAMES[p.team], p.role, round(min(p.detections) / fps, 1),
             round(max(p.detections) / fps, 1), round(s.seconds, 1), round(s.distance, 1),
             _number(60 * s.distance / s.seconds if s.seconds else np.nan, 1),
             round(s.high_speed_distance, 1), _number(s.top_speed), s.sprints)
            for p, s in ((people[pid], stats[pid]) for pid in sorted(stats))])

    teams = {}
    for team in (0, 1):
        mine = [stats[p.id] for p in a.players if p.team == team and p.role != REFEREE]
        passing = team_stats(a.events, team)
        seconds = sum(s.seconds for s in mine)
        distance = sum(s.distance for s in mine)
        teams[TEAM_NAMES[team]] = {
            "kit_bgr": list(a.team_colours[team]),
            "possession_percent": round(possession_share([p.team for p in a.possession])[team], 1),
            # Per player per minute, so it doesn't depend on how many players were in view.
            "metres_per_player_minute": round(60 * distance / seconds, 1) if seconds else None,
            "high_speed_share": round(sum(s.high_speed_distance for s in mine) / distance, 3)
            if distance else None,
            "sprints": sum(s.sprints for s in mine),
            "passes": passing.attempted,
            "passes_completed": passing.completed,
            "pass_accuracy_percent": _number_or_none(passing.accuracy),
            "progressive_passes": passing.progressive,
            "crosses": passing.crosses,
            "interceptions": passing.interceptions,
            "tackles": passing.tackles,
            "final_third_entries": passing.entries,
        }
    summary = {
        "frames": len(a.records),
        "fps": round(fps, 3),
        "duration_s": round(len(a.records) / fps, 1),
        "pitch_m": [105, 68],
        "ball_seen_share": round(np.mean([b is not None for b in a.ball]), 3),
        "people_tracked": len(a.players),
        "teams": teams,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return folder
