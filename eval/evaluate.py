"""
Scores the pipeline against hand-labelled frames. Run from the repo root:

    python -m eval.evaluate

match_labels.csv holds one row per labelled frame: ball centre in source pixels and
the team in possession ("left" = defends the left goal). Blank = not judged.
"""

import csv
from pathlib import Path

import numpy as np

from dashboard import BALL_MODEL_PATH, PITCH_MODEL_PATH, PLAYERS_MODEL_PATH, VIDEO_PATH
from src.pipeline.analyse import MatchAnalysis, analyse

LABELS = Path(__file__).with_name("match_labels.csv")
BALL_TOLERANCE = 15          # pixels at 1920x1080
TEAMS = {"left": 0, "right": 1}


def evaluate(analysis: MatchAnalysis) -> None:
    ball, team = [], []
    with open(LABELS, newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["frame"])
            if row["ball_x"]:
                truth = np.array([float(row["ball_x"]), float(row["ball_y"])])
                found = analysis.ball[i]
                ball.append((i, found is not None
                             and np.linalg.norm(found.image - truth) <= BALL_TOLERANCE))
            if row["possession"]:
                team.append((i, analysis.possession[i].team == TEAMS[row["possession"]]))
    for name, results in (("Ball position", ball), ("Possession", team)):
        good = sum(ok for _, ok in results)
        print(f"{name}: {good}/{len(results)} correct ({100 * good / len(results):.0f}%), "
              f"wrong at frames {[i for i, ok in results if not ok]}")


if __name__ == "__main__":
    from ultralytics import YOLO

    from src.pipeline.collect import collect

    evaluate(analyse(*collect(VIDEO_PATH, YOLO(PLAYERS_MODEL_PATH), YOLO(BALL_MODEL_PATH),
                              YOLO(PITCH_MODEL_PATH))))
