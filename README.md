# pitch-vision

![CI Status](https://github.com/CarterFitzgerald/pitch-vision/actions/workflows/ci.yml/badge.svg)

A football match analysis system built with computer vision and machine learning. It takes match video from a tactical camera, detects and tracks the players and the ball, maps everyone onto a real pitch in metres, tells the teams apart by shirt colour, and measures possession, passes, speed and distance. The results are saved as data files and a dashboard video, and can be explored in an interactive Streamlit dashboard. Detection uses YOLO26 models trained on three Roboflow datasets, with the ball model fine-tuned on hand-checked frames from full matches.

> **Status:** In development. Detection, tracking, pitch mapping, teams, possession, passes and other events, speed and distance, data export, the dashboard video and the first version of the interactive dashboard are working. Tactical analysis is next.

---

## What it does

- **Player and ball detection** — A YOLO26 model finds players, goalkeepers and referees. A second YOLO26 model, trained only on balls, runs alongside it.
- **Pitch mapping** — Every pixel is converted to metres on a 105 × 68 m pitch. A keypoint model makes a rough first guess, which is snapped onto the white lines visible in the frame, then follows the camera as it pans and zooms.
- **Stable players** — ByteTrack follows players frame to frame. Broken tracks are rejoined using pitch position and shirt colour, so a player keeps one number.
- **Teams** — The two most common shirt colours become the teams, with no manual labelling. People in other shirts are goalkeepers or officials, told apart by where that shirt is usually seen. Goalkeepers are assigned to the team defending their end.
- **Ball path** — A search over the whole clip finds the most plausible route through all ball detections, which skips false detections that would need an impossible jump. Marks on the grass and spare balls beside the pitch are found by the fact that they never move, and ignored. Gaps of up to a second are filled in.
- **Possession** — Based on who controls the ball within 2 m on the pitch. A team keeps possession while its pass is travelling.
- **Passes and events** — The gap between one player's control of the ball and the next becomes a completed pass, a failed pass with an interception, or a tackle. Headers and first-time passes are picked up from sharp changes in the ball's direction beside a player. Passes are counted [the way Opta does](https://www.statsperform.com/opta-event-definitions/): through balls, goal kicks and free kicks are passes, while crosses and throw-ins are separate events. Progressive passes (at least 10 m closer to goal) and entries into the final third by the left, centre or right are marked too.
- **Speed and distance** — Positions are smoothed over about a second, because box jitter alone would add 40–60% to the distance run. Anything faster than 10.5 m/s is treated as a tracking error and left out. High-speed running (over 19.8 km/h) and sprints (over 25.2 km/h for a second) are counted.
- **Data export** — Every run writes `tracks.csv`, `ball.csv`, `possession.csv`, `events.csv`, `players.csv`, `summary.json` and a pass map (`pass_map.png`) to `output/<video name>/`, in metres on the pitch.
- **Interactive dashboard** — A Streamlit app that reads the exported files: team comparison, possession over time, an event timeline, event replay, pass maps, final-third entries, a player table and downloads, with a time filter. Features still to come are shown as "Planned" cards.
- **Dashboard video** — Annotated video with event captions, beside possession bars, pass counts, running rates, the speed of the player on the ball and a top-down map, saved to `output/<video name>_dashboard.mp4`.

---

## Architecture

The clip is analysed in full before anything is drawn, so decisions can use what happens next as well as what came before.

```
 Pass 1: collect.py                        Pass 2: analyse.py
 ──────────────────                        ──────────────────
 Video frame                               All frames
   ├── YOLO26 players ── ByteTrack ──────►   ├── identity.py     players, roles, teams
   ├── YOLO26 ball ── all candidates ────►   ├── ball_path.py    one plausible ball path
   └── YOLO26-pose ── PitchMapper ───────►   ├── possession_tracker.py
                                             ├── touches.py, events.py   passes and more
        (rough guess → snap to lines         └── movement.py     speed and distance
         → follow camera motion)                       │
                                                       ▼
                                           export.py ──────────► CSV and JSON files, pass map
                                           dashboard_view.py ──► dashboard video
                                                       │
                                                       ▼
                                           app.py (Streamlit) reads both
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
- **OpenCV** — video reading and drawing; **PyAV** — H.264 video that plays in a browser
- **Streamlit** and **Plotly** — interactive dashboard; **pandas** — its tables
- **SciPy** — line fitting, track matching and smoothing
- **NumPy** — numerical processing
- **pytest** and **ruff** — tests on synthetic scenes and error checks, run by GitHub Actions on every push and pull request

---

## Project structure

```
pitch-vision/
├── .github/workflows/ci.yml   # CI checks
├── data/                      # Datasets and input video (gitignored)
│   ├── players/
│   ├── ball/
│   ├── field/
│   └── video/                 # Your match clips
├── runs/                      # Training output and weights (gitignored)
├── output/                    # Dashboard videos and data files (gitignored)
├── src/
│   ├── pipeline/              # video.py, collect.py (models), analyse.py, export.py, records.py
│   ├── pitch/                 # mapper.py (pixels → metres), template.py (pitch markings)
│   ├── tracking/              # tracker.py, identity.py, ball_path.py
│   ├── analytics/             # teams.py, possession_tracker.py, touches.py, events.py, movement.py
│   ├── render/                # dashboard_view.py, pass_map.py
│   ├── app/                   # data.py, charts.py (used by app.py)
│   └── training/              # train_*.py, ball_data.py (extra ball data)
├── eval/                      # Hand-labelled frames and scoring script
├── tests/
├── dashboard.py               # Entry point: runs the full pipeline
├── app.py                     # Interactive dashboard (Streamlit)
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
2. Place a match clip in `data/video/`. It should be one continuous shot from a tactical camera.
3. Train the models (below) or place existing weights under `runs/`.

> Install PyTorch **before** `requirements.txt`. Otherwise Windows installs the CPU-only build.

---

## Usage

### Train the detection models

Run from the repo root (requires the datasets in `data/`):

```bash
python src/training/train_players.py
python src/training/train_field.py
python -m src.training.train_ball --base
```

The pipeline is set up for the fine-tuned ball model described next. To run it with the `--base` model instead, set `BALL_MODEL_PATH` in `dashboard.py` to `runs/detect/runs/ball/yolo26x_v3/weights/best.pt` and `BALL_SIZE = 1280` in `src/pipeline/collect.py`.

### Fine-tune the ball model on your own matches

```bash
python -m src.training.ball_data sample data/video/my_match.mp4   # pick frames, guess the ball
python -m src.training.ball_data label                            # confirm or correct each guess
python -m src.training.ball_data build                            # combine with data/ball
python -m src.training.train_ball                                 # fine-tune the current model
python -m eval.evaluate --ball-model runs/detect/runs/ball/yolo26x_match/weights/best.pt --ball-size 2560
```

Half of the sampled frames are random and half are ones the model is unsure about. Sections used for scoring are found automatically and never trained on, so the scoring clips have to be in `data/video/`. Only keep the new weights if the last command scores better than the model you have.

### Run the dashboard

```bash
python dashboard.py --video data/video/match.mp4
```

- The clip is analysed first, then rendered. Analysis runs at about 4 frames per second on an RTX 5070 Ti, so a 30-second clip takes about three minutes and a 90-minute match about nine hours.
- Press **Q** to close the preview during rendering; the video is still saved.
- Output is written to `output/<video name>_dashboard.mp4`, or wherever `--output` says. Add `--no-video` to write only the data files.
- Data files go to `output/<video name>/`. Positions are in metres: x from the left goal line (0–105), y from the far touchline (0–68). Team A defends the left goal.
- Videos at 50 or 60 fps are analysed at half that rate, which saves time and loses little.
- Model paths are set at the top of `dashboard.py`. Update them if your training runs saved weights elsewhere.

### Open the interactive dashboard

```bash
streamlit run app.py
```

It lists every clip analysed with `dashboard.py` and needs no GPU or models. Clips analysed before `events.csv` was added have to be analysed again.

### Tests and evaluation

```bash
pip install pytest
python -m pytest
python -m eval.evaluate           # every labelled clip (needs the models and videos)
python -m eval.evaluate match_2   # one clip
```

Labels for `data/video/<name>.mp4` are in `eval/labels/`. The videos themselves are not in this repo.

---

## Results

### Models (validation sets)

| Model | Measures | mAP50 | mAP50-95 |
|---|---|---|---|
| Players (YOLO26) | Boxes | 0.910 | 0.629 |
| Ball (YOLO26) | Boxes | 0.939 | 0.614 |
| Ball, fine-tuned on our own matches (in use) | Boxes | 0.745 | 0.426 |
| Pitch (YOLO26-pose) | Pitch box | 0.970 | 0.725 |
| Pitch (YOLO26-pose) | Keypoints | 0.613 | 0.216 |

The first ball score is flattering: Roboflow's training and validation images come from the same 14 clips. The fine-tuned model is checked on clips and match sections it never trained on, which is a harder test. It was trained on 600 hand-checked frames from two full matches, at the size it now runs at (frames scaled to 2560 pixels wide), so it sees small balls better and learnt not to mistake white boots and shirt numbers for one.

The pitch keypoints are weak on their own, which is why they are only used as a first guess and then corrected against the visible lines.

### Full pipeline

Scored against hand-labelled frames from three clips of three different matches. Where a score has changed, the first number is from before the pipeline was adapted to new matches (better shirt colours, referee and goalkeeper rules, ignoring marks on the grass, then the fine-tuned ball model):

| | `match_2` | `match` | `match_4` |
|---|---|---|---|
| Footage | 30 s, 1080p, day | 3:30, 1080p, night | 3:25, 720p, night |
| Ball in the right place | 46 → 45 / 47 | 15 → 27 / 30 | 18 / 21 |
| Correct team in possession | 43 / 46 | 21 → 25 / 26 | 13 → 17 / 21 |
| Outfield players on the right team | 158 / 160 | 149 → 152 / 152 | 81 → 136 / 144 |
| Goalkeepers recognised | 4 / 4 | 2 → 5 / 5 | 6 / 6 |
| Referees recognised | 20 / 21 | 4 → 13 / 14 | 6 → 7 / 12 |
| Passes found | 9 / 10 | 29 / 29 | 14 / 16 |
| Of those, completed or failed correctly | 8 / 9 | 29 / 29 | 10 / 13 |
| False passes | 0 | 1 | 9 |
| Passes counted in total (by eye → program) | 10 → 9 | 29 → 35 | 16 → 25 |

These three clips were used to find and fix problems, so expect somewhat lower scores on a new match. `match_2` also comes from a match that appears in the Roboflow training images, which flatters it. What is still wrong is mostly detection:

- **Ball**: the misses left are balls held in a goalkeeper's hands, waiting on the corner spot, or blurred by a hard pass.
- **Referees**: most misses in `match_4` are assistant referees on the touchline who are never tracked.

Passes were labelled by eye over the whole of all three clips, 55 in total. Moments too unclear to judge, such as goalmouth scrambles, aren't scored, which is why the total for `match` is higher than its passes and false passes together. The rules were adjusted on these same passes and only six of them failed, so treat the pass figures as a guide rather than a measured accuracy. The count is still too high on `match_4`, mostly because of stoppages and long balls. Crosses, throw-ins, interceptions, tackles and final-third entries have not been scored.

"In the right place" means within 15 pixels at 1080p, scaled for other sizes. Frames that couldn't be judged by eye are left out. Another clip is being held back as a final test and is not used for development.

---

## Roadmap

- [x] Dataset acquisition and inspection
- [x] Phase 1 — YOLO26 detection training (players + ball)
- [x] Phase 2 — ByteTrack multi-object tracking
- [x] Phase 3 — Team classification + possession tracking
- [x] Live dashboard with possession and stats panel
- [x] Pitch mapping in metres, stable players, goalkeeper teams and a top-down map
- [x] Data export (tracks, ball, possession, players), speed and distance
- [x] Testing and tuning on three different matches, with a ball model fine-tuned on match footage
- [x] Event detection: passes, pass map, progressive passes, interceptions, tackles, final-third entries
- [ ] Passing network
- [ ] Tactical analysis: territory, pressure, formations, expected threat
- [x] Interactive Streamlit dashboard with a timeline, event replay, pass maps and downloads
- [ ] Player comparison, PDF report and confidence indicators in the dashboard
- [ ] Full matches: save and resume, half-time side swap, and a final score on unseen footage

---

## Known limitations

- **Tactical camera only** — All test clips are one continuous shot from a high tactical camera. Broadcast cuts, replays and close-ups are untested.
- **New footage** — Tuned on three matches, so a new one may score lower (see [Results](#results)).
- **Marks on the grass** — A spot that keeps looking like a ball is ignored, so a real ball resting exactly there is missed too.
- **Balls in the air** — Positions assume the ball is on the ground, so a high ball appears further away on the map than it really is.
- **Contested balls** — Possession can go to the wrong side when players from both teams are within reach.
- **Stoppages** — The program doesn't know when play has stopped, so a ball kicked back for a free kick or throw-in can be counted as a pass. Moments when the ball can barely be seen are left out, which removes some of them.
- **Failed passes** — Long and high balls are the hardest: one can be missed, or the wrong player credited with receiving it. Tackles in a crowd are rough guesses.
- **Crosses and throw-ins** — Told apart from passes only by where they start and end, so some are still counted as passes or missed.
- **Similar kits** — Teams must wear clearly different shirt colours, and a goalkeeper dressed much like an outfield team may be counted as one of its players.
- **Pitch size** — Assumed to be 105 × 68 m.
- **Team names** — Team A is always the side defending the left goal, so the names would swap at half-time.
- **Per-player figures** — A player who leaves the picture and can't be recognised again gets a new number, so `players.csv` can split one player into several rows, especially on low-resolution footage. Team figures are given per player per minute and aren't affected.
- **Speed** — Measured from video at 25 fps, so it is smoothed: short bursts read slower than they were, and a pitch-mapping slip during a very fast pan can add about 1 m/s for a second or two.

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
