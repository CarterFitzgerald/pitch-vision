"""
Analyse a match clip and write the annotated dashboard video.

    python dashboard.py --video data/video/match.mp4
    python dashboard.py --video data/video/match.mp4 --no-video     # data files only
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

DEFAULT_VIDEO = "data/video/match.mp4"

PLAYERS_MODEL_PATH = "runs/detect/runs/players/yolo26x/weights/best.pt"
BALL_MODEL_PATH = "runs/detect/runs/ball/yolo26x_match/weights/best.pt"
PITCH_MODEL_PATH = "runs/pose/runs/field/yolo26x_pose/weights/best.pt"


def render(analysis, video_path: str, output_path: str) -> None:
    from src.pipeline.video import Video
    from src.render.dashboard_view import DASHBOARD_SIZE, DashboardView

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    view = DashboardView(analysis)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             analysis.fps, DASHBOARD_SIZE)
    if not writer.isOpened():
        raise OSError(f"Cannot write to {output_path}")
    preview = True
    for i, frame in zip(range(len(analysis.records)), Video(video_path).frames()):
        image = view.draw(frame, i)
        writer.write(image)
        if preview:
            cv2.imshow("Pitch Vision", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                preview = False
    writer.release()
    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse a match clip.")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="clip to analyse")
    parser.add_argument("--output", help="default: output/<video name>_dashboard.mp4")
    parser.add_argument("--no-video", action="store_true", help="write the data files only")
    args = parser.parse_args()
    output = args.output or f"output/{Path(args.video).stem}_dashboard.mp4"
    data = Path("output") / Path(args.video).stem

    for path in (args.video, PLAYERS_MODEL_PATH, BALL_MODEL_PATH, PITCH_MODEL_PATH):
        if not os.path.exists(path):
            print(f"ERROR: file not found: {path}")
            return 1

    from ultralytics import YOLO

    from src.analytics.possession_tracker import possession_share
    from src.pipeline.analyse import analyse
    from src.pipeline.collect import collect
    from src.pipeline.export import export

    def progress(done, total):
        if done % 50 == 0 or done == total:
            print(f"  frame {done}/{total}")

    steps = 3 if args.no_video else 4
    print(f"1/{steps} Detecting players, ball and pitch...")
    records, fps = collect(args.video, YOLO(PLAYERS_MODEL_PATH), YOLO(BALL_MODEL_PATH),
                           YOLO(PITCH_MODEL_PATH), progress)
    print(f"2/{steps} Working out players, ball path and possession...")
    analysis = analyse(records, fps)
    print(f"3/{steps} Writing data files to {data}...")
    export(analysis, data)
    if not args.no_video:
        print(f"4/{steps} Rendering (press Q to close the preview; the video still saves)...")
        render(analysis, args.video, output)
        print(f"Saved {output}")

    a, b = possession_share([p.team for p in analysis.possession])
    print(f"Possession: Team A {a:.1f}%, Team B {b:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
