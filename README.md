# pitch-vision

![CI Status](https://github.com/CarterFitzgerald/pitch-vision/actions/workflows/ci.yml/badge.svg)

A football match analysis system built with computer vision and machine learning. It processes broadcast video to detect and track players and the ball, classify teams by jersey colour, estimate ball possession, and render everything into a live dashboard video. Detection uses fine-tuned YOLO26 models trained on three Roboflow datasets.

> **Status:** In development. Detection, tracking, team classification, possession and the dashboard are working. Speed and distance estimation (Phase 4) is next.

---

## What it does

- **Player & ball detection** — A YOLO26 model detects players, goalkeepers and referees. A second, dedicated YOLO26 ball model (4,948 training images) runs on the full-resolution frame, and its detections are merged with the players model's ball detections using NMS. Detections too close to the frame edge are rejected.
- **Multi-object tracking** — Persistent IDs across frames using ByteTrack (Roboflow `trackers`), with separate trackers for players and the ball.
- **Ball position recovery** — When the ball isn't detected, its position is estimated from recent velocity for up to 12 frames, then marked as lost. Possession is only updated while the ball position is confident.
- **Team classification** — KMeans clustering on torso crops (grass pixels filtered out) splits players into Team A / Team B without manual labelling. Per-player smoothing stops team assignments flickering between frames.
- **Ball possession** — The player whose feet are closest to the ball (within a pixel threshold) is assigned possession each frame. Shown as a rolling ~12 second window and as an overall percentage.
- **Live dashboard** — The annotated match video sits beside a stats panel with possession bars, per-frame player counts, ball status (detected / estimated / lost) and a ball trail map. The result is saved to `output/dashboard.mp4`.

---

## Architecture

```
Video frame
    │
    ├── YOLO26 players model ── players, goalkeepers, referees (+ ball candidates)
    │
    └── YOLO26 ball model (full resolution, imgsz 1280)
                │
         Merge ball detections (NMS) + edge filter
                │
         ByteTrack (tracking IDs)
                │
    ┌───────────┼──────────────────┐
    │           │                  │
 KMeans team   Ball interpolator   Possession tracker
 classifier    (velocity           (nearest player's feet
 (smoothed)     extrapolation)      to the ball)
    │           │                  │
    └───────────┴──────────┬───────┘
                           │
              Dashboard render (video + stats panel)
                           │
                 output/dashboard.mp4
```

The pitch keypoint model (YOLO26-pose) is trained but not yet used in the dashboard. It is planned for Phase 4.

---

## Datasets

Three datasets from [Roboflow Universe](https://universe.roboflow.com), all CC BY 4.0:

| Dataset | Format | Images | Classes |
|---|---|---|---|
| [football-players-detection v20](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/20) | YOLO26 | 372 | ball, goalkeeper, player, referee |
| [football-ball-detection v4](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg/dataset/4) | YOLO26 | 4,948 | ball |
| [football-field-detection v18](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi/dataset/18) | YOLO26-pose | 317 | pitch (32 keypoints) |

Datasets are not included in this repo. Download them from the links above and place them under `data/` (see [Setup](#setup)).

---

## Tech stack

- **Python 3.13+** (64-bit; CI runs 3.13)
- **PyTorch** (CUDA build recommended for an NVIDIA GPU)
- **YOLO26 / YOLO26-pose** (Ultralytics) — player, ball and pitch keypoint detection
- **trackers** (Roboflow) — ByteTrack multi-object tracking
- **supervision** — detections handling and annotation
- **OpenCV** — video I/O and drawing
- **scikit-learn** — KMeans jersey colour clustering
- **NumPy** — numerical processing

---

## Project structure

```
pitch-vision/
├── .github/workflows/ci.yml   # CI checks
├── data/                      # Datasets and input video (gitignored)
│   ├── players/
│   ├── ball/
│   ├── field/
│   └── video/match.mp4        # Your broadcast clip
├── runs/                      # Training output and weights (gitignored)
├── output/                    # Dashboard video output (gitignored)
├── src/
│   ├── analytics/
│   │   ├── team_classifier.py
│   │   └── possession_tracker.py
│   ├── tracking/
│   │   ├── tracker.py
│   │   └── ball_interpolator.py
│   └── training/
│       ├── train_players.py
│       ├── train_ball.py
│       └── train_field.py
├── dashboard.py               # Entry point: runs the full pipeline
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone the repo
git clone https://github.com/CarterFitzgerald/pitch-vision.git
cd pitch-vision

# Create a virtual environment (64-bit Python required for PyTorch)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# For an NVIDIA GPU, install the CUDA build of PyTorch first
# (cu128 supports RTX 50-series; pick the build for your GPU at pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install the remaining dependencies
pip install -r requirements.txt

# Check that PyTorch can see your GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Then:

1. Download the datasets from Roboflow (links above) and extract them to `data/players`, `data/ball` and `data/field`.
2. Place a broadcast match clip at `data/video/match.mp4`.
3. Train the models (below) or place existing weights under `runs/`.

> Install PyTorch **before** `requirements.txt`. Otherwise Windows installs the CPU-only build.

---

## Usage

### Train the detection models

Run from the repo root (requires the datasets in `data/`):

```bash
python src/training/train_players.py
python src/training/train_ball.py
python src/training/train_field.py   # trained for Phase 4; not used by the dashboard yet
```

### Run the dashboard

```bash
python dashboard.py
```

- Press **Q** to close the live preview; processing continues and the video is still saved.
- Output is written to `output/dashboard.mp4`.
- Model paths, thresholds and the video path are set in the config block at the top of `dashboard.py`. The default model paths are `runs/detect/runs/players/yolo26x/weights/best.pt` and `runs/detect/runs/ball/yolo26x_v3/weights/best.pt`, so update them if your training runs saved the weights elsewhere.

---

## Results

| Model | mAP50 | mAP50-95 |
|---|---|---|
| Players (YOLO26) | 0.910 | 0.629 |
| Ball (YOLO26) | 0.898 | 0.586 |
| Field keypoints (YOLO26-pose) | 0.970 | 0.725 |

---

## Roadmap

- [x] Dataset acquisition and inspection
- [x] Phase 1 — YOLO26 detection training (players + ball)
- [x] Phase 2 — ByteTrack multi-object tracking
- [x] Phase 3 — Team classification + possession tracking
- [x] Live dashboard with possession, stats panel and ball trail map
- [ ] Phase 4 — Speed and distance estimation using the pitch keypoint model for perspective-correct measurements

---

## Known limitations

- **Ball detection** — The ball is often missed, especially when it's in the air, which affects possession tracking and the ball trail map. Already tried: full-resolution ball inference, a dedicated ball model, merging two models' detections, and velocity-based position recovery. Ideas still to try:
  - A larger and more diverse ball dataset
  - A separate model for aerial ball detection
  - Optical flow to follow the ball when it isn't detected
- **Possession** — Based on pixel distance at the dashboard's 960×540 resolution, not real pitch distance, so it's approximate until Phase 4 adds perspective correction.
- **Team labels** — Teams are labelled A and B from jersey colour only, with no club names or sides.
- **Fixed configuration** — Model paths, thresholds and the input video are set in constants in `dashboard.py`, with no command-line options yet.

---

## Acknowledgements

This project was inspired by the Roboflow tutorial **"Football AI Tutorial: From Basics to Advanced Stats with Python"** by [Piotr Skalski](https://github.com/SkalskiP) at Roboflow (August 2024).

- 📺 [Watch the tutorial on YouTube](https://www.youtube.com/watch?v=aBVGKoNZQUw)
- 📝 [Accompanying blog posts on the Roboflow blog](https://blog.roboflow.com/track-football-players/)
- 🔬 [roboflow/sports — open source sports CV tools](https://github.com/roboflow/sports)

This implementation extends the original tutorial with YOLO26 (in place of YOLOv8), a dedicated ball model, causal ball tracking, a smoothed team classifier and a live dashboard. The tutorial-based pipeline this project started from is preserved under the git tag `legacy-tutorial-pipeline`.

All three datasets were created and published by Roboflow under CC BY 4.0:

| Dataset | Author | Link |
|---|---|---|
| football-players-detection | Roboflow | [v20](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/20) |
| football-ball-detection | Roboflow | [v4](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg/dataset/4) |
| football-field-detection | Roboflow | [v18](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi/dataset/18) |

---

## License

Datasets used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code MIT.
