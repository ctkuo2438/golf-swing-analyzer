# Golf Swing Analyzer

A Python tool for analyzing golf swing mechanics from video using computer vision. The analyzer extracts pose landmarks via MediaPipe Pose, computes kinematic metrics (spine tilt, head stability, swing tempo, hip-shoulder separation), and provides both CLI analysis and an interactive Streamlit dashboard.

## Features

- **Pose Extraction** — Detects body landmarks (33 points) from MP4 video using MediaPipe BlazePose
- **Skeleton Overlay** — Draws annotated video with skeleton visualization
- **Landmark Export** — Saves pose data to JSON and CSV formats for external analysis
- **Kinematic Analysis** — Computes swing metrics:
  - Spine tilt angle (forward lean at address and through backswing)
  - Head stability (displacement from address position)
  - Swing tempo (backswing-to-downswing duration ratio)
  - Hip-shoulder separation (velocity analysis for kinematic sequence)
  - Wrist speed (left/right velocity normalization)
- **Matplotlib Reports** — Generates multi-frame kinematic summary charts
- **Interactive Dashboard** — Streamlit UI for frame scrubbing, metric visualization, and swing assessment

## Installation

### Prerequisites

- Python 3.10+
- Virtual environment at `.venv` (or activate your own)

### Setup

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core dependencies
uv pip install -e .

# Optional: Install Streamlit for dashboard
uv pip install -e ".[viz]"

# Optional: Install test dependencies
uv pip install -e ".[dev]"
```

**Important:** Always activate `.venv` before running commands:
```bash
source .venv/bin/activate
```

## Usage

### CLI: Analyze a Swing Video

```bash
# Basic usage: extract pose and create annotated video
golf-analyzer swing.mp4

# Outputs to ./output/ by default:
#   swing_landmarks.json      — All detected landmarks
#   swing_landmarks.csv       — Landmark CSV for kinematic analysis
#   swing_annotated.mp4       — Video with skeleton overlay
```

#### CLI Options

```
golf-analyzer INPUT_PATH [OPTIONS]

Positional Arguments:
  INPUT_PATH                     Path to the input MP4 video file

Optional Arguments:
  --output-dir DIR               Output directory (default: ./output)
  --min-detection-confidence C   Pose detection confidence 0–1 (default: 0.5)
  --min-tracking-confidence C    Pose tracking confidence 0–1 (default: 0.5)
  --no-video                     Skip writing annotated output video
  --analyze                      Run kinematic analysis and generate matplotlib plots
  --address-frame N              Frame index of address position for head stability calc (default: 0)
```

#### Examples

```bash
# Extract landmarks and generate kinematic plots
golf-analyzer swing.mp4 --analyze

# High confidence detection, save to custom folder
golf-analyzer swing.mp4 --output-dir results/ --min-detection-confidence 0.7

# Skip video output, just export landmark data
golf-analyzer swing.mp4 --no-video --analyze
```

### Streamlit Dashboard: Interactive Visualization

```bash
# Run the interactive dashboard
streamlit run src/golf_analyzer/streamlit_app.py
```

**Controls:**
- Upload an MP4 video (annotated output from CLI analysis)
- Upload a CSV with landmark data
- Use the **Frame slider** to scrub through the video
- Click **jump buttons** (→ T/A, ▲ Top, ⚡ Imp) to navigate key swing moments
- View **kinematic metrics** in real-time: spine tilt, head displacement, wrist speed
- See **kinematic charts** with automatic cursor tracking
- Read **swing assessment report** with benchmarks and recommendations

## Development

### Run Tests

```bash
# Activate virtual environment
source .venv/bin/activate

# Run all tests with coverage report
pytest

# Run specific test file
pytest tests/test_video_reader.py

# Show coverage details
pytest --cov=golf_analyzer --cov-report=term-missing
```

### Project Structure

```
golf/
├── src/golf_analyzer/
│   ├── __main__.py                 — CLI entry point
│   ├── cli.py                      — Argument parsing
│   ├── pose_estimator.py           — MediaPipe Pose wrapper
│   ├── video_reader.py             — MP4 frame iteration
│   ├── video_writer.py             — Annotated video output
│   ├── overlay.py                  — Skeleton visualization
│   ├── kinematics.py               — Swing metric computation
│   ├── kinematic_plots.py          — Matplotlib chart generation
│   ├── streamlit_app.py            — Interactive dashboard
│   ├── exporter.py                 — CSV/JSON export
│   └── model.py                    — Data types (PoseResult, etc.)
├── tests/
│   ├── conftest.py                 — pytest fixtures
│   ├── test_video_reader.py
│   ├── test_overlay.py
│   ├── test_exporter.py
│   └── __init__.py
├── pyproject.toml                  — Package metadata & dependencies
├── CLAUDE.md                       — Project conventions
└── README.md                       — This file
```

### Key Modules

| Module | Purpose |
|--------|---------|
| `cli.py` | Parse command-line arguments |
| `pose_estimator.py` | Wrap MediaPipe Pose detection model |
| `video_reader.py` | Iterate MP4 frames with metadata (FPS, resolution) |
| `video_writer.py` | Write annotated frames to MP4 output |
| `overlay.py` | Draw 33-point skeleton on frames |
| `model.py` | Data types: `PoseResult`, `FrameLandmarks` |
| `exporter.py` | Export landmarks to CSV and JSON formats |
| `kinematics.py` | Compute swing metrics from landmark sequences |
| `kinematic_plots.py` | Generate matplotlib summary charts |
| `streamlit_app.py` | Interactive dashboard for exploration |

### Kinematic Metrics Explained

**Spine Tilt** — Angle between shoulder midpoint and hip midpoint relative to vertical. At address, good posture is approximately −45° to −55°.

**Head Displacement** — Euclidean distance of nose from its position at the address frame, normalized by shoulder width.

**Swing Tempo** — Ratio of backswing duration to downswing duration. Pro golfers typically swing 2.5–3.0 : 1 (slower backswing, quicker downswing).

**Hip-Shoulder Separation** — Horizontal (x-axis) velocity of hip and shoulder midpoints. In good kinematic sequence, hips reach peak velocity before shoulders during the downswing.

**Wrist Speed** — Normalized velocity magnitude of left and right wrist joints.

### Test Coverage

Target: **80%+ coverage**

```bash
pytest --cov=golf_analyzer --cov-report=html
# Open htmlcov/index.html
```

## Dependencies

<!-- AUTO-GENERATED: Core Dependencies -->
| Package | Version | Purpose |
|---------|---------|---------|
| opencv-python-headless | ≥4.8 | Video I/O and frame processing |
| mediapipe | ≥0.10, <1.0 | Pose detection model |
| numpy | ≥1.24 | Numerical computation |
| scipy | ≥1.10 | Signal processing (smoothing, peak detection) |
| matplotlib | ≥3.7 | Chart rendering |

**Optional (Development & Visualization):**
| Package | Version | Purpose |
|---------|---------|---------|
| pytest | ≥7.0 | Test framework |
| pytest-cov | ≥4.0 | Coverage reporting |
| streamlit | ≥1.30 | Interactive dashboard |

<!-- END AUTO-GENERATED -->

## Troubleshooting

### No Pose Detected

- Increase `--min-detection-confidence` threshold (currently 0.5)
- Ensure video is well-lit and the golfer is fully visible
- Check video resolution (works best at 480p–1080p)

### Slow Performance

- Use `--no-video` to skip annotated video output (most CPU-intensive step)
- Reduce `--min-tracking-confidence` to 0.3 if poses are jittery
- MediaPipe runs on CPU; GPU support would require custom compilation

### Kinematic Plots Not Generated

- Ensure `--analyze` flag is set
- Check that pose was detected in at least 10% of frames
- Verify output directory has write permissions

## License

Proprietary — Internal use only.

---

**Last Updated:** 2026-04-05
