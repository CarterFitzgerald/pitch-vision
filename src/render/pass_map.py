"""Draws each team's passes on a pitch, both teams attacking to the right."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.analytics.events import PASS, attacking, team_stats
from src.pipeline.analyse import MatchAnalysis
from src.pitch.template import LENGTH, WIDTH, pitch_polylines

SCALE = 8                                   # pixels per metre
MARGIN, HEADER, FOOTER = 30, 74, 44
BACKGROUND, LINE = (32, 26, 24), (110, 100, 95)
TEXT, MUTED = (235, 235, 235), (165, 160, 155)
COMPLETE, PROGRESSIVE, FAILED = (225, 190, 120), (60, 200, 255), (110, 105, 235)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _style(event) -> tuple[str, tuple[int, int, int]]:
    if not event.complete:
        return "failed", FAILED
    return ("progressive", PROGRESSIVE) if event.progressive else ("completed", COMPLETE)


def _pixel(xy) -> tuple[int, int]:
    x, y = np.clip(xy[0], -2, LENGTH + 2), np.clip(xy[1], -2, WIDTH + 2)
    return round(MARGIN + x * SCALE), round(HEADER + y * SCALE)


def _dashed(image, a, b, colour) -> None:
    a, b = np.array(a, float), np.array(b, float)
    n = max(1, int(np.linalg.norm(b - a) // 7))
    for i in range(0, n, 2):
        p, q = a + (b - a) * i / n, a + (b - a) * min(i + 1, n) / n
        cv2.line(image, tuple(p.astype(int)), tuple(q.astype(int)), colour, 2, cv2.LINE_AA)


def _team_map(analysis: MatchAnalysis, team: int) -> np.ndarray:
    width, height = round(LENGTH * SCALE) + 2 * MARGIN, round(WIDTH * SCALE) + HEADER + FOOTER
    image = np.full((height, width, 3), BACKGROUND, np.uint8)
    for line in pitch_polylines():
        cv2.polylines(image, [np.array([_pixel(p) for p in line])], False, LINE, 1, cv2.LINE_AA)

    stats = team_stats(analysis.events, team)
    cv2.circle(image, (MARGIN + 8, 26), 8, analysis.team_colours[team], -1, cv2.LINE_AA)
    cv2.putText(image, f"Team {'AB'[team]} passes", (MARGIN + 26, 33), FONT, 0.75, TEXT, 2, cv2.LINE_AA)
    summary = "No passes" if not stats.attempted else (
        f"{stats.completed} of {stats.attempted} completed ({stats.accuracy:.0f}%), "
        f"{stats.progressive} progressive")
    cv2.putText(image, summary, (MARGIN, 60), FONT, 0.5, MUTED, 1, cv2.LINE_AA)

    # Progressive passes last, so they stay on top.
    passes = [e for e in analysis.events if e.type == PASS and e.team == team]
    for e in sorted(passes, key=lambda e: e.progressive):
        name, colour = _style(e)
        a, b = (_pixel(attacking(p, team)) for p in (e.start, e.end))
        if name == "failed":
            _dashed(image, a, b, colour)
            cv2.drawMarker(image, b, colour, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        else:
            tip = min(0.3, 10 / max(1.0, float(np.hypot(b[0] - a[0], b[1] - a[1]))))
            cv2.arrowedLine(image, a, b, colour, 2, cv2.LINE_AA, tipLength=tip)
        cv2.circle(image, a, 3, colour, -1, cv2.LINE_AA)

    x, y = MARGIN, height - 16
    for name, colour in (("Completed", COMPLETE), ("Progressive", PROGRESSIVE), ("Failed", FAILED)):
        if name == "Failed":
            _dashed(image, (x, y - 4), (x + 28, y - 4), colour)
        else:
            cv2.arrowedLine(image, (x, y - 4), (x + 28, y - 4), colour, 2, cv2.LINE_AA, tipLength=0.3)
        cv2.putText(image, name, (x + 36, y), FONT, 0.45, MUTED, 1, cv2.LINE_AA)
        x += 145
    text = "Attacking direction ->"
    (w, _), _ = cv2.getTextSize(text, FONT, 0.45, 1)
    cv2.putText(image, text, (width - MARGIN - w, y), FONT, 0.45, MUTED, 1, cv2.LINE_AA)
    return image


def draw_pass_map(analysis: MatchAnalysis) -> np.ndarray:
    return np.vstack([_team_map(analysis, 0), _team_map(analysis, 1)])


def save_pass_map(analysis: MatchAnalysis, path: str | Path) -> None:
    ok, data = cv2.imencode(".png", draw_pass_map(analysis))
    if not ok:
        raise OSError(f"Cannot write {path}")
    Path(path).write_bytes(data.tobytes())      # cv2.imwrite fails on non-English paths
