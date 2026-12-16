"""Raw per-frame observations shared by the analysis steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

CLASS_BALL, CLASS_GOALKEEPER, CLASS_PLAYER, CLASS_REFEREE = range(4)


@dataclass
class FrameRecord:
    boxes: np.ndarray                     # (n, 4) people, xyxy in source pixels
    classes: np.ndarray                   # (n,)
    track_ids: np.ndarray                 # (n,) raw ByteTrack ids, -1 = untracked
    colours: np.ndarray                   # (n, 3) jersey colour in Lab, NaN if unknown
    feet: np.ndarray                      # (n, 2) metres, NaN if no pitch mapping
    balls: np.ndarray                     # (m, 5) candidates: xyxy, confidence
    pitch_to_image: Optional[np.ndarray]  # (3, 3) homography or None
    pitch_score: float


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box: where the person or ball touches the ground."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
