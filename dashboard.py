"""Analyse a match clip and write the annotated dashboard video."""

import os
import sys

import cv2

VIDEO_PATH = "data/video/match.mp4"
OUTPUT_PATH = "output/dashboard.mp4"

PLAYERS_MODEL_PATH = "runs/detect/runs/players/yolo26x/weights/best.pt"
BALL_MODEL_PATH = "runs/detect/runs/ball/yolo26x_v3/weights/best.pt"
PITCH_MODEL_PATH = "runs/pose/runs/field/yolo26x_pose/weights/best.pt"


def render(analysis, video_path: str, output_path: str) -> None:
    from src.render.dashboard_view import DASHBOARD_SIZE, DashboardView

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    view = DashboardView(analysis)
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             analysis.fps, DASHBOARD_SIZE)
    if not writer.isOpened():
        raise OSError(f"Cannot write to {output_path}")
    preview = True
    for i in range(len(analysis.records)):
        ok, frame = cap.read()
        if not ok:
            break
        image = view.draw(frame, i)
        writer.write(image)
        if preview:
            cv2.imshow("Pitch Vision", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                preview = False
    cap.release()
    writer.release()
    cv2.destroyAllWindows()


def main() -> int:
    for path in (VIDEO_PATH, PLAYERS_MODEL_PATH, BALL_MODEL_PATH, PITCH_MODEL_PATH):
        if not os.path.exists(path):
            print(f"ERROR: file not found: {path}")
            return 1

    from ultralytics import YOLO

    from src.analytics.possession_tracker import possession_share
    from src.pipeline.analyse import analyse
    from src.pipeline.collect import collect

    def progress(done, total):
        if done % 50 == 0 or done == total:
            print(f"  frame {done}/{total}")

    print("1/3 Detecting players, ball and pitch...")
    records, fps = collect(VIDEO_PATH, YOLO(PLAYERS_MODEL_PATH), YOLO(BALL_MODEL_PATH),
                           YOLO(PITCH_MODEL_PATH), progress)
    print("2/3 Working out players, ball path and possession...")
    analysis = analyse(records, fps)
    print("3/3 Rendering (press Q to close the preview; the video still saves)...")
    render(analysis, VIDEO_PATH, OUTPUT_PATH)

    a, b = possession_share([p.team for p in analysis.possession])
    print(f"Saved {OUTPUT_PATH}. Possession: Team A {a:.1f}%, Team B {b:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
