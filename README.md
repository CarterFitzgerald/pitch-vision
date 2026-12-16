# pitch-vision

![CI Status](https://github.com/CarterFitzgerald/pitch-vision/actions/workflows/ci.yml/badge.svg)

A football match analysis system built with computer vision and machine learning. It processes broadcast video to detect and track players and the ball, map everyone onto a real pitch in metres, classify teams by jersey colour, measure possession, and render everything into a dashboard video. Detection uses fine-tuned YOLO26 models trained on three Roboflow datasets.

> **Status:** In development. Detection, tracking, pitch mapping, teams, possession and the dashboard are working. Structured data export is next.

---

## What it does

- **Player and ball detection** — A YOLO26 model finds players, goalkeepers and referees. A second YOLO26 model, trained only on balls, runs alongside it.
- **Pitch mapping** — Every pixel is converted to metres on a 105 × 68 m pitch. A keypoint model makes a rough first guess, which is snapped onto the white lines visible in the frame, then follows the camera as it pans and zooms.
- **Stable players** — ByteTrack follows players frame to frame. Broken tracks are rejoined using pitch position and shirt colour, so a player keeps one number.
- **Teams** — The two most common shirt colours become the teams, with no manual labelling. Goalkeepers wear neither colour, so they are assigned to the team defending their end.
- **Ball path** — A search over the whole clip finds the most plausible route through all ball detections, which skips false detections that would need an impossible jump. Gaps of up to a second are filled in.
- **Possession** — Based on who controls the ball within 2 m on the pitch. A team keeps possession while its pass is travelling.
- **Dashboard** — Annotated video beside possession bars and a top-down map of both teams and the ball, saved to `output/dashboard.mp4`.

---

## Architecture

The clip is analysed in full before anything is drawn, so decisions can use what happens next as well as what came before.

```
 Pass 1: collect.py                        Pass 2: analyse.py
 ──────────────────                        ──────────────────
 Video frame                               All frames
   ├── YOLO26 players ── ByteTrack ──────►   ├── identity.py     players, roles, teams
   ├── YOLO26 ball ── all candidates ────►   ├── ball_path.py    one plausible ball path
   └── YOLO26-pose ── PitchMapper ───────►   └── possession_tracker.py
        (rough guess → snap to lines                   │
         → follow camera motion)                       ▼
                                           dashboard_view.py ──► output/dashboard.mp4
```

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
- **SciPy** — line fitting and track matching
- **NumPy** — numerical processing
- **pytest** — tests on synthetic scenes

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
│   ├── pipeline/              # collect.py (models), analyse.py, records.py
│   ├── pitch/                 # mapper.py (pixels → metres), template.py (pitch markings)
│   ├── tracking/              # tracker.py, identity.py, ball_path.py
│   ├── analytics/             # teams.py, possession_tracker.py
│   ├── render/                # dashboard_view.py
│   └── training/              # train_players.py, train_ball.py, train_field.py
├── eval/                      # Hand-labelled frames and scoring script
├── tests/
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
python src/training/train_field.py
```

### Run the dashboard

```bash
python dashboard.py
```

- The clip is analysed first, then rendered. A 30-second clip takes about two minutes on an RTX 5070 Ti.
- Press **Q** to close the preview during rendering; the video is still saved.
- Output is written to `output/dashboard.mp4`.
- Model and video paths are set at the top of `dashboard.py`. Update them if your training runs saved weights elsewhere.

### Tests and evaluation

```bash
pip install pytest
python -m pytest
python -m eval.evaluate   # needs the models and the original clip
```

---

## Results

### Models (validation sets)

| Model | Measures | mAP50 | mAP50-95 |
|---|---|---|---|
| Players (YOLO26) | Boxes | 0.910 | 0.629 |
| Ball (YOLO26) | Boxes | 0.939 | 0.614 |
| Pitch (YOLO26-pose) | Pitch box | 0.970 | 0.725 |
| Pitch (YOLO26-pose) | Keypoints | 0.613 | 0.216 |

The pitch keypoints are weak on their own, which is why they are only used as a first guess and then corrected against the visible lines.

### Full pipeline

Checked against hand-labelled frames from one 30-second clip, sampled every 15 frames:

| | Before | Now |
|---|---|---|
| Ball within 15 px (1080p) | 33 / 47 | 46 / 47 |
| Correct team in possession | 19 / 46 | 43 / 46 |

"Before" is the earlier frame-by-frame version, which gave no team possession while a pass was travelling. Frames where the ball or possession couldn't be judged by eye are excluded. The possession rules were developed on this same clip, so expect lower scores on new footage.

---

## Roadmap

- [x] Dataset acquisition and inspection
- [x] Phase 1 — YOLO26 detection training (players + ball)
- [x] Phase 2 — ByteTrack multi-object tracking
- [x] Phase 3 — Team classification + possession tracking
- [x] Live dashboard with possession and stats panel
- [x] Pitch mapping in metres, stable players, goalkeeper teams and a top-down map
- [ ] Structured data export (tracks, ball, events), speed and distance
- [ ] Event detection: passes, pass map, passing network, final-third entries
- [ ] Interactive Streamlit dashboard
- [ ] Tactical analysis: territory, pressure, formations, expected threat

---

## Known limitations

- **One test clip** — Accuracy has only been measured on 30 seconds of a single match, filmed by one continuous tactical camera. Broadcast cuts, replays and close-ups are untested.
- **Balls in the air** — Positions assume the ball is on the ground, so a high ball appears further away on the map than it really is.
- **Contested balls** — Possession can go to the wrong side when players from both teams are within reach.
- **Similar kits** — Teams must wear clearly different shirt colours.
- **Pitch size** — Assumed to be 105 × 68 m.
- **Team names** — Team A is always the side defending the left goal, so the names would swap at half-time.

---

## Acknowledgements

This project was inspired by the Roboflow tutorial **"Football AI Tutorial: From Basics to Advanced Stats with Python"** by [Piotr Skalski](https://github.com/SkalskiP) at Roboflow (August 2024).

- 📺 [Watch the tutorial on YouTube](https://www.youtube.com/watch?v=aBVGKoNZQUw)
- 📝 [Accompanying blog posts on the Roboflow blog](https://blog.roboflow.com/track-football-players/)
- 🔬 [roboflow/sports — open source sports CV tools](https://github.com/roboflow/sports)

This implementation extends the original tutorial with YOLO26 (in place of YOLOv8), a dedicated ball model, line-fitted pitch mapping, whole-clip ball and player tracking, and a custom dashboard. The tutorial-based pipeline this project started from is preserved under the git tag `legacy-tutorial-pipeline`.

All three datasets were created and published by Roboflow under CC BY 4.0:

| Dataset | Author | Link |
|---|---|---|
| football-players-detection | Roboflow | [v20](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/20) |
| football-ball-detection | Roboflow | [v4](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg/dataset/4) |
| football-field-detection | Roboflow | [v18](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi/dataset/18) |

---

## License

Datasets used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code MIT.
