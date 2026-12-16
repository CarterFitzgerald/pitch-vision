"""First pass: run the models over the video and record raw observations per frame."""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
import supervision as sv

from src.analytics.teams import jersey_colour
from src.pipeline.records import CLASS_BALL, FrameRecord, foot_points
from src.pitch.mapper import PitchMapper
from src.tracking.tracker import PlayerTracker

PLAYERS_CONF = 0.3
BALL_CONF = 0.08
BALL_IOU = 0.3
MODEL_SIZE = 1280


def make_keypoint_fn(model) -> Callable[[np.ndarray], Optional[np.ndarray]]:
    """The pitch model was trained on frames squashed to a square, so match that."""
    def keypoints(frame: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        square = cv2.resize(frame, (MODEL_SIZE, MODEL_SIZE))
        result = model(square, imgsz=MODEL_SIZE, verbose=False)[0]
        if len(result.boxes) == 0:
            return None
        best = int(result.boxes.conf.argmax())
        points = result.keypoints.data[best].cpu().numpy().astype(float)
        points[:, 0] *= w / MODEL_SIZE
        points[:, 1] *= h / MODEL_SIZE
        return points
    return keypoints


def ball_candidates(players: sv.Detections, ball: sv.Detections) -> np.ndarray:
    """All ball detections from both models, overlapping ones merged."""
    found = [d for d in (players[players.class_id == CLASS_BALL], ball) if len(d)]
    if not found:
        return np.empty((0, 5))
    boxes = np.vstack([np.c_[d.xyxy, d.confidence] for d in found])
    keep = []
    for i in np.argsort(-boxes[:, 4]):
        centre = (boxes[i, :2] + boxes[i, 2:4]) / 2
        if all(np.linalg.norm(centre - (boxes[j, :2] + boxes[j, 2:4]) / 2) > 8 for j in keep):
            keep.append(i)
    return boxes[keep]


def collect(video_path, players_model, ball_model, pitch_model, progress=None) -> tuple[list[FrameRecord], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video at {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    tracker = PlayerTracker(fps=fps)
    mapper = PitchMapper(make_keypoint_fn(pitch_model), size)
    records: list[FrameRecord] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detected = sv.Detections.from_ultralytics(players_model(
            frame, conf=PLAYERS_CONF, imgsz=MODEL_SIZE, verbose=False)[0])
        ball = sv.Detections.from_ultralytics(ball_model(
            frame, conf=BALL_CONF, iou=BALL_IOU, imgsz=MODEL_SIZE, verbose=False)[0])

        people = detected[detected.class_id != CLASS_BALL].with_nms(0.7, class_agnostic=True)
        people = tracker.update_players(people)
        mapper.update(frame, people.xyxy)

        colours = [jersey_colour(frame, box) for box in people.xyxy]
        records.append(FrameRecord(
            boxes=people.xyxy.astype(float),
            classes=people.class_id.astype(int),
            track_ids=(people.tracker_id.astype(int) if people.tracker_id is not None
                       else np.full(len(people), -1)),
            colours=np.array(colours, float).reshape(-1, 3),
            feet=mapper.to_pitch(foot_points(people.xyxy)),
            balls=ball_candidates(detected, ball),
            pitch_to_image=mapper.pitch_to_image if mapper.is_valid else None,
            pitch_score=mapper.score,
        ))
        if progress:
            progress(len(records), total)
    cap.release()
    return records, fps
