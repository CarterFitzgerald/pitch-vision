"""Reads a video at no more than about 30 frames per second."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

TARGET_FPS = 30


def frame_step(fps: float) -> int:
    """Use every nth frame: 25 and 30 fps are kept whole, 50 and 60 fps are halved."""
    return max(1, round(fps / TARGET_FPS))


class Video:
    def __init__(self, path: str):
        self.path = path
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video at {path}")
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        self.step = frame_step(source_fps)
        self.fps = source_fps / self.step              # rate of the frames yielded below
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.frame_count = -(-int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // self.step)
        cap.release()

    def frames(self) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(self.path)
        try:
            index = 0
            while cap.grab():
                if index % self.step == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    yield frame
                index += 1
        finally:
            cap.release()
