"""
Trains the ball model. Run from the repo root:

    python -m src.training.train_ball --base       # first model, from the Roboflow data
    python -m src.training.train_ball              # fine-tune it on data/ball_combined,
                                                   # after the steps in ball_data.py
    python -m src.training.train_ball --resume     # carry on after stopping fine-tuning
"""

import argparse
import os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

RUNS = Path("runs/detect/runs/ball")
BASE_NAME, NAME = "yolo26x_v3", "yolo26x_match"
BASE_DATA, DATA = "data/ball/data.yaml", "data/ball_combined/data.yaml"
START_FROM = RUNS / BASE_NAME / "weights/best.pt"
WEIGHTS = RUNS / NAME / "weights"

# No mosaic in either: it shrinks the ball until nothing is left of it.
COMMON = dict(imgsz=1280, batch=2, project="runs/ball", optimizer="AdamW", weight_decay=0.001,
              mosaic=0.0, box=12.0, hsv_h=0.02, hsv_s=0.5, fliplr=0.5, translate=0.1)
BASE = dict(epochs=150, patience=40, workers=0, lr0=0.0001, lrf=0.001, warmup_epochs=8,
            close_mosaic=0, cls=0.2, dropout=0.1, hsv_v=0.3, scale=0.3)
# Same model shown new examples, so smaller steps and fewer of them.
FINE_TUNE = dict(epochs=40, patience=12, workers=2, lr0=0.00005, lrf=0.05, warmup_epochs=1,
                 cls=0.5, hsv_v=0.4, scale=0.4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", action="store_true", help="train the first model from scratch")
    parser.add_argument("--resume", action="store_true", help="continue a stopped fine-tuning run")
    parser.add_argument("--epochs", type=int, help="default: 150 for --base, otherwise 40")
    parser.add_argument("--name", help="folder name for the run")
    args = parser.parse_args()

    if args.base:
        needed, weights, settings = [BASE_DATA], "yolo26x.pt", {**BASE, "data": BASE_DATA, "name": BASE_NAME}
    else:
        needed, weights, settings = [DATA, START_FROM], START_FROM, {**FINE_TUNE, "data": DATA, "name": NAME}
    if args.resume:
        needed = [WEIGHTS / "last.pt"]
    for path in needed:
        if not Path(path).exists():
            raise SystemExit(f"{path} not found. See 'Usage' in README.md for the steps before this one.")

    from ultralytics import YOLO

    if args.resume:
        YOLO(str(WEIGHTS / "last.pt")).train(resume=True)
        return
    if args.epochs:
        settings["epochs"] = args.epochs
    if args.name:
        settings["name"] = args.name
    results = YOLO(str(weights)).train(**COMMON, **settings)
    print(f"Best weights: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
