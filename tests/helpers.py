"""Synthetic scenes: a camera looking at the pitch, and players walking on it."""

import cv2
import numpy as np

from src.pipeline.records import CLASS_PLAYER, FrameRecord
from src.pitch.mapper import project
from src.pitch.template import pitch_polylines

FPS = 25.0
SIZE = (1920, 1080)
WHITE_KIT, GREEN_KIT, BLACK_KIT = (225, 125, 125), (230, 90, 166), (60, 125, 130)


def camera(pan: float = 0.0) -> np.ndarray:
    """Homography from pitch metres to pixels; pan shifts the view along x in metres."""
    corners = np.float32([(25, 0), (80, 0), (75, 68), (30, 68)]) + np.float32([pan, 0])
    image = np.float32([(150, 250), (1770, 250), (1900, 1000), (20, 1000)])
    return cv2.getPerspectiveTransform(corners, image).astype(float)


def draw_pitch(h: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    image = np.full((SIZE[1], SIZE[0], 3), (50, 125, 60), np.uint8)
    for line in pitch_polylines():
        dense = np.vstack([np.linspace(a, b, 40) for a, b in zip(line[:-1], line[1:])])
        pts = project(h, dense).clip(-5000, 5000).astype(int)
        cv2.polylines(image, [pts], False, (235, 240, 235), 5, cv2.LINE_AA)
    noise = rng.integers(-6, 7, image.shape)
    return (image + noise).clip(0, 255).astype(np.uint8)


def record(people=(), balls=(), h=None) -> FrameRecord:
    """people: (track id, kit, (x, y) metres[, class]); balls: (x, y, confidence) pixels."""
    h = camera() if h is None else h
    feet = np.array([p[2] for p in people], float).reshape(-1, 2)
    px = project(h, feet)
    return FrameRecord(
        boxes=np.c_[px[:, 0] - 15, px[:, 1] - 80, px[:, 0] + 15, px[:, 1]],
        classes=np.array([p[3] if len(p) > 3 else CLASS_PLAYER for p in people], int),
        track_ids=np.array([p[0] for p in people], int),
        colours=np.array([p[1] for p in people], float).reshape(-1, 3),
        feet=feet,
        balls=np.array([(x - 6, y - 6, x + 6, y + 6, c) for x, y, c in balls], float).reshape(-1, 5),
        pitch_to_image=h,
        pitch_score=1.0,
    )
