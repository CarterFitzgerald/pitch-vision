"""Loads an analysed clip (the files written by export.py) and works out its figures."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import pandas as pd

FILES = ("tracks", "ball", "possession", "events", "players")
TEAMS = ("A", "B")
HIGH_SPEED = 5.5            # m/s, as in movement.py


@dataclass(frozen=True)
class Match:
    name: str
    folder: Path
    summary: dict
    tracks: pd.DataFrame
    possession: pd.DataFrame
    events: pd.DataFrame
    players: pd.DataFrame

    @property
    def fps(self) -> float:
        return self.summary["fps"]

    @property
    def duration(self) -> float:
        return self.summary["duration_s"]

    @property
    def video(self) -> Optional[Path]:
        path = self.folder.parent / f"{self.name}_dashboard.mp4"
        return path if path.exists() else None

    def between(self, start: float, end: float) -> "Match":
        def cut(table):
            return table[table.time_s.between(start, end)]
        return replace(self, tracks=cut(self.tracks), possession=cut(self.possession),
                       events=cut(self.events))


def list_matches(output: Path) -> list[str]:
    """Clips with a full set of data files. Older runs without events are left out."""
    return sorted(p.parent.name for p in output.glob("*/summary.json")
                  if all((p.parent / f"{f}.csv").exists() for f in FILES))


def load_match(output: Path, name: str) -> Match:
    folder = output / name
    # Text columns stay text even when every cell is empty.
    text = {c: str for c in ("type", "team", "role", "complete", "progressive", "corridor", "method")}
    tables = {f: pd.read_csv(folder / f"{f}.csv", dtype=text)
              for f in FILES if f != "ball"}
    for table in tables.values():
        for column in table.columns.intersection(list(text)):
            table[column] = table[column].fillna("")
    summary = json.loads((folder / "summary.json").read_text())
    return Match(name=name, folder=folder, summary=summary, **tables)


def kit_colour(match: Match, team: str) -> str:
    b, g, r = match.summary["teams"][team]["kit_bgr"]
    return f"#{r:02x}{g:02x}{b:02x}"


def team_figures(match: Match, team: str) -> dict[str, Optional[float]]:
    """Headline figures for one team. None where there is nothing to measure."""
    held = match.possession.team
    mine = match.events[match.events.team == team]
    passes = mine[mine.type == "pass"]
    done = int((passes.complete == "yes").sum())
    speed = match.tracks[(match.tracks.team == team) & (match.tracks.role != "referee")].speed_m_s.dropna()
    known = held.isin(TEAMS).sum()
    return {
        "possession": 100 * (held == team).sum() / known if known else None,
        "passes": len(passes),
        "completed": done,
        "accuracy": 100 * done / len(passes) if len(passes) else None,
        "progressive": int((passes.progressive == "yes").sum()),
        "crosses": int((mine.type == "cross").sum()),
        "entries": int((mine.type == "final_third_entry").sum()),
        "interceptions": int((mine.type == "interception").sum()),
        "tackles": int((mine.type == "tackle").sum()),
        "metres_per_minute": 60 * speed.mean() if len(speed) else None,
        "high_speed_share": 100 * speed[speed >= HIGH_SPEED].sum() / speed.sum()
        if speed.sum() > 0 else None,
    }


def possession_over_time(match: Match, seconds: float) -> pd.DataFrame:
    """Share of each stretch held by A, B and nobody. Columns: start, A, B, nobody."""
    if match.possession.empty:
        return pd.DataFrame(columns=["start", "A", "B", "nobody"])
    start = (match.possession.time_s // seconds) * seconds
    held = match.possession.team.where(match.possession.team.isin(TEAMS), "nobody")
    table = pd.crosstab(start, held, normalize="index") * 100
    table = table.reindex(columns=["A", "B", "nobody"], fill_value=0.0)
    return table.rename_axis("start").reset_index()


def attacking_right(events: pd.DataFrame) -> pd.DataFrame:
    """Turns Team B's events around, so both teams attack to the right."""
    out, flip = events.copy(), events.team == "B"
    for column, size in (("x_m", 105), ("end_x_m", 105), ("y_m", 68), ("end_y_m", 68)):
        out[column] = out[column].astype(float).where(~flip, size - out[column])
    return out


def corridor_entries(match: Match) -> pd.DataFrame:
    """Final third entries, one row per corridor and one column per team."""
    e = match.events[match.events.type == "final_third_entry"]
    return pd.crosstab(e.corridor, e.team).reindex(
        index=["left", "centre", "right"], columns=list(TEAMS), fill_value=0)


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def zipped(folder: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                z.write(path, path.name)
    return buffer.getvalue()
