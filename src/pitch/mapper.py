"""
PitchMapper: maps image pixels to pitch metres, one frame at a time.

1. The keypoint model gives a rough pitch position (often several metres out).
2. That guess is snapped onto the white lines actually visible in the frame.
3. Between frames, camera motion is measured from background features, so the
   mapping follows pans and zooms smoothly and is re-snapped to the lines.

A broadcast camera pans and zooms from a fixed spot, so one homography describes
the motion of the whole static scene, stands included.
"""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from src.pitch.template import KEYPOINTS, LENGTH, WIDTH, sample_lines

WORK_W, WORK_H = 1280, 720          # resolution used for line fitting
KEYPOINT_CONF = 0.5
MIN_SCORE = 0.60                    # share of expected line points found in the image
INIT_SCORE = 0.80                   # a fresh start must fit much better: wrong ones reach 0.74
REINIT_AFTER = 5                    # consecutive weak frames before asking the model again
INLIER_PX = 3.0

KeypointFn = Callable[[np.ndarray], Optional[np.ndarray]]


def project(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return points
    p = np.c_[points, np.ones(len(points))] @ h.T
    w = np.where(np.abs(p[:, 2:]) < 1e-9, 1e-9, p[:, 2:])
    return p[:, :2] / w


def line_mask(image: np.ndarray, boxes: Optional[np.ndarray] = None) -> np.ndarray:
    """Binary mask of thin, bright, unsaturated strokes lying on grass."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grass)
    if n < 2:
        return np.zeros(image.shape[:2], np.uint8)
    field = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

    # Whiteness = weakest channel, which stays low on green grass even in sunlight.
    white = image.min(axis=2)
    stroke = cv2.morphologyEx(white, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    mask = ((stroke > 22) & (field > 0)).astype(np.uint8)

    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
            mask[max(0, y1 - 3):y2 + 3, max(0, x1 - 3):x2 + 3] = 0

    # Drop specks: real line fragments are long.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = extent >= 18
    keep[0] = False
    return keep[labels].astype(np.uint8)


class PitchMapper:
    def __init__(self, keypoint_fn: KeypointFn, frame_size: tuple[int, int]):
        """
        keypoint_fn: full-size frame -> (32, 3) array of x, y, confidence, or None.
        frame_size:  (width, height) of the frames passed to update().
        """
        self._keypoints = keypoint_fn
        w, h = frame_size
        self._to_work = np.diag([WORK_W / w, WORK_H / h, 1.0])
        self._lines = sample_lines()
        self._h: Optional[np.ndarray] = None      # pitch metres -> work pixels
        self._prev_grey: Optional[np.ndarray] = None
        self._prev_boxes: Optional[np.ndarray] = None
        self._weak = 0
        self.score = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def is_valid(self) -> bool:
        return self._h is not None and self._weak <= REINIT_AFTER

    @property
    def pitch_to_image(self) -> Optional[np.ndarray]:
        return np.linalg.inv(self._to_work) @ self._h if self._h is not None else None

    def to_pitch(self, points: np.ndarray) -> np.ndarray:
        """Image pixels -> metres. NaN rows when there is no valid mapping."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if not self.is_valid:
            return np.full_like(points, np.nan)
        return project(np.linalg.inv(self._h) @ self._to_work, points)

    def update(self, frame: np.ndarray, boxes: Optional[np.ndarray] = None) -> bool:
        """boxes: people to ignore, as xyxy in frame pixels."""
        work = cv2.resize(frame, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        if boxes is not None and len(boxes):
            boxes = np.asarray(boxes) * np.tile(np.diag(self._to_work)[:2], 2)
        mask = line_mask(work, boxes)
        dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) if mask.any() \
            else np.full(mask.shape, 99.0, np.float32)

        h, score = None, 0.0
        if self._h is not None and self._prev_grey is not None:
            motion = self._camera_motion(self._prev_grey, grey, self._prev_boxes)
            if motion is not None:
                moved = motion @ self._h
                h, score = moved, self._score(moved, dist)
                snapped = self._snap(moved, dist, (8.0, 4.0))
                s = self._score(snapped, dist)
                if s >= score:
                    h, score = snapped, s

        if h is None or (score < MIN_SCORE and self._weak >= REINIT_AFTER):
            fresh, s = self._initialise(frame, dist)
            if fresh is not None and s >= INIT_SCORE and s > score:
                h, score = fresh, s

        self._prev_grey, self._prev_boxes = grey, boxes
        self.score = score
        self._weak = 0 if score >= MIN_SCORE else self._weak + 1
        if h is not None:
            self._h = h / h[2, 2]
        elif self._weak > REINIT_AFTER:
            self._h = None
        return self.is_valid

    # ── Steps ─────────────────────────────────────────────────────────────────

    def _initialise(self, frame, dist):
        kp = self._keypoints(frame)
        if kp is None:
            return None, 0.0
        ok = kp[:, 2] > KEYPOINT_CONF
        if ok.sum() < 4:
            return None, 0.0
        image = project(self._to_work, kp[ok, :2])
        guess, _ = cv2.findHomography(KEYPOINTS[ok], image, cv2.RANSAC, 15.0)
        if guess is None:
            return None, 0.0
        # The model can be ~10 m out, so try sliding the guess and keep the best fit.
        starts = []
        for dx in range(-12, 13, 2):
            for dy in (-3, 0, 3):
                h = guess @ np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
                h = self._snap(h, dist, (40.0,), max_points=250)
                starts.append((self._score(h, dist), h))
        starts.sort(key=lambda s: -s[0])
        best = max(((self._score(h, dist), h) for h in
                    (self._snap(h, dist, (20.0, 8.0, 4.0)) for _, h in starts[:5])),
                   key=lambda s: s[0])
        return best[1], best[0]

    def _visible(self, h, margin=0):
        p = np.c_[self._lines, np.ones(len(self._lines))] @ h.T
        front = p[:, 2] * np.sign(h[2] @ [LENGTH / 2, WIDTH / 2, 1]) > 1e-6
        xy = p[:, :2] / np.where(front, p[:, 2], 1)[:, None]
        return front & (xy[:, 0] >= -margin) & (xy[:, 0] < WORK_W + margin) \
            & (xy[:, 1] >= -margin) & (xy[:, 1] < WORK_H + margin)

    def _score(self, h, dist) -> float:
        seen = self._visible(h)
        if seen.sum() < 60:
            return 0.0
        xy = project(h, self._lines[seen]).astype(int)
        return float(np.mean(dist[xy[:, 1].clip(0, WORK_H - 1),
                                  xy[:, 0].clip(0, WORK_W - 1)] <= INLIER_PX))

    def _snap(self, h, dist, scales, max_points=600):
        """Adjust h so the projected template lies on detected line pixels."""
        norm = np.array([[2 / WORK_W, 0, -1], [0, 2 / WORK_H, -1], [0, 0, 1.0]])
        inv = np.linalg.inv(norm)

        def build(d, base):
            m = np.array([[1 + d[0], d[1], d[2]], [d[3], 1 + d[4], d[5]], [d[6], d[7], 1]])
            return inv @ m @ norm @ base

        for scale in scales:
            seen = np.flatnonzero(self._visible(h))
            if len(seen) < 60:
                return h
            pts = self._lines[seen[:: max(1, len(seen) // max_points)]]

            def residual(d):
                xy = project(build(d, h), pts).astype(np.float32)
                v = cv2.remap(dist, xy[:, :1], xy[:, 1:], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)[:, 0]
                # Saturating cost: far-away pixels carry no pull.
                return np.r_[np.sqrt(1 - np.exp(-(v / scale) ** 2)), 0.3 * d]

            h = build(least_squares(residual, np.zeros(8), diff_step=1e-3, max_nfev=12).x, h)
        return h

    @staticmethod
    def _camera_motion(prev, cur, boxes):
        mask = np.full(prev.shape, 255, np.uint8)
        if boxes is not None:
            for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
                mask[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0
        p0 = cv2.goodFeaturesToTrack(prev, 600, 0.01, 12, mask=mask)
        if p0 is None or len(p0) < 20:
            return None
        p1, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() == 1
        if ok.sum() < 20:
            return None
        m, inliers = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)
        return m if m is not None and inliers.mean() > 0.4 else None
