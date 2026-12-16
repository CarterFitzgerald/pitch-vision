"""Pitch geometry in metres: origin at the top-left corner, x along the touchline."""

import numpy as np

LENGTH = 105.0
WIDTH = 68.0

PENALTY_DEPTH, PENALTY_WIDTH = 16.5, 40.32
GOAL_AREA_DEPTH, GOAL_AREA_WIDTH = 5.5, 18.32
CIRCLE_RADIUS = 9.15
PENALTY_SPOT = 11.0

_PA0, _PA1 = (WIDTH - PENALTY_WIDTH) / 2, (WIDTH + PENALTY_WIDTH) / 2
_GA0, _GA1 = (WIDTH - GOAL_AREA_WIDTH) / 2, (WIDTH + GOAL_AREA_WIDTH) / 2


def _left_half_keypoints() -> list[tuple[float, float]]:
    return [
        (0, 0), (0, _PA0), (0, _GA0), (0, _GA1), (0, _PA1), (0, WIDTH),
        (GOAL_AREA_DEPTH, _GA0), (GOAL_AREA_DEPTH, _GA1),
        (PENALTY_SPOT, WIDTH / 2),
        (PENALTY_DEPTH, _PA0), (PENALTY_DEPTH, _GA0),
        (PENALTY_DEPTH, _GA1), (PENALTY_DEPTH, _PA1),
    ]


def _right_half_keypoints() -> list[tuple[float, float]]:
    x = LENGTH
    return [
        (x - PENALTY_DEPTH, _PA0), (x - PENALTY_DEPTH, _GA0),
        (x - PENALTY_DEPTH, _GA1), (x - PENALTY_DEPTH, _PA1),
        (x - PENALTY_SPOT, WIDTH / 2),
        (x - GOAL_AREA_DEPTH, _GA0), (x - GOAL_AREA_DEPTH, _GA1),
        (x, 0), (x, _PA0), (x, _GA0), (x, _GA1), (x, _PA1), (x, WIDTH),
    ]


# The 32 keypoints, in the order used by the football-field-detection dataset.
KEYPOINTS = np.array(
    _left_half_keypoints()
    + [
        (LENGTH / 2, 0), (LENGTH / 2, WIDTH / 2 - CIRCLE_RADIUS),
        (LENGTH / 2, WIDTH / 2 + CIRCLE_RADIUS), (LENGTH / 2, WIDTH),
    ]
    + _right_half_keypoints()
    + [(LENGTH / 2 - CIRCLE_RADIUS, WIDTH / 2), (LENGTH / 2 + CIRCLE_RADIUS, WIDTH / 2)],
    dtype=np.float64,
)


def _arc(cx: float, start: float, end: float, n: int = 60) -> np.ndarray:
    t = np.linspace(start, end, n)
    return np.c_[cx + CIRCLE_RADIUS * np.cos(t), WIDTH / 2 + CIRCLE_RADIUS * np.sin(t)]


def pitch_polylines() -> list[np.ndarray]:
    """Every painted line on the pitch, as polylines in metres."""
    half = np.arccos((PENALTY_DEPTH - PENALTY_SPOT) / CIRCLE_RADIUS)
    lines = [
        np.array([(0, 0), (LENGTH, 0), (LENGTH, WIDTH), (0, WIDTH), (0, 0)], float),
        np.array([(LENGTH / 2, 0), (LENGTH / 2, WIDTH)], float),
        _arc(LENGTH / 2, 0, 2 * np.pi),
        _arc(PENALTY_SPOT, -half, half),
        _arc(LENGTH - PENALTY_SPOT, np.pi - half, np.pi + half),
    ]
    for depth, y0, y1 in ((PENALTY_DEPTH, _PA0, _PA1), (GOAL_AREA_DEPTH, _GA0, _GA1)):
        lines.append(np.array([(0, y0), (depth, y0), (depth, y1), (0, y1)], float))
        lines.append(np.array([(LENGTH, y0), (LENGTH - depth, y0),
                               (LENGTH - depth, y1), (LENGTH, y1)], float))
    return lines


def sample_lines(spacing: float = 0.5) -> np.ndarray:
    """Points spaced evenly along every painted line, in metres."""
    points = []
    for line in pitch_polylines():
        for a, b in zip(line[:-1], line[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            points.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(points)
