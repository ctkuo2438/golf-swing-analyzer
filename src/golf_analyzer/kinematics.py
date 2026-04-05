"""
Kinematic analysis of golf swing from exported CSV landmark data.

Computes per-frame metrics:
  - Spine tilt angle (shoulder-mid to hip-mid vs vertical)
  - Head stability (nose displacement from address frame)
  - Swing tempo (backswing/downswing ratio via wrist speed peaks)
  - Hip-shoulder separation rate (horizontal velocity comparison)
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import find_peaks, savgol_filter

logger = logging.getLogger(__name__)

# BlazePose landmark indices (mediapipe.tasks.vision.PoseLandmark order)
_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24
_LEFT_WRIST = 15
_RIGHT_WRIST = 16

_MIN_FRAMES_FOR_TEMPO = 10


@dataclass(frozen=True)
class TempoResult:
    """Swing tempo analysis result."""

    takeaway_frame: int          # first frame wrist speed exceeds 10% of max
    top_of_backswing_frame: int
    impact_frame: int
    backswing_frames: int        # top_of_backswing - takeaway
    downswing_frames: int        # impact - top_of_backswing
    tempo_ratio: float           # backswing / downswing; ideal ~3:1


@dataclass(frozen=True)
class KinematicReport:
    """Full kinematic analysis report for one swing video."""

    timestamps_ms: np.ndarray       # shape (N,)
    spine_tilt_deg: np.ndarray      # shape (N,), NaN where no pose
    head_displacement: np.ndarray   # shape (N,), NaN where no pose
    left_wrist_speed: np.ndarray    # shape (N,), NaN where no pose
    right_wrist_speed: np.ndarray   # shape (N,), NaN where no pose
    hip_mid_vx: np.ndarray          # shape (N,), NaN where no pose
    shoulder_mid_vx: np.ndarray     # shape (N,), NaN where no pose
    tempo: Optional[TempoResult]
    fps: float


def load_landmarks_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load landmark CSV into numpy arrays.

    Returns:
        frame_indices: shape (N,) int array
        timestamps_ms: shape (N,) float array
        landmarks: shape (N, 33, 4) float array [x, y, z, visibility]
                   NaN for frames where no pose was detected
    """
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        rows = list(reader)

    n = len(rows)
    frame_indices = np.empty(n, dtype=np.int32)
    timestamps_ms = np.empty(n, dtype=np.float64)
    landmarks = np.full((n, 33, 4), np.nan, dtype=np.float64)

    for i, row in enumerate(rows):
        frame_indices[i] = int(row[0])
        timestamps_ms[i] = float(row[1])
        # Columns 2..134: groups of 4 per landmark (x, y, z, visibility)
        if row[2] != "":  # pose was detected
            for lm_idx in range(33):
                col = 2 + lm_idx * 4
                landmarks[i, lm_idx, 0] = float(row[col])      # x
                landmarks[i, lm_idx, 1] = float(row[col + 1])  # y
                landmarks[i, lm_idx, 2] = float(row[col + 2])  # z
                landmarks[i, lm_idx, 3] = float(row[col + 3])  # visibility

    return frame_indices, timestamps_ms, landmarks


def _smooth(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing, interpolating NaN gaps before filtering.

    The NaN mask is restored after smoothing so callers can still detect
    missing-pose frames.
    """
    # window_length must be a positive odd integer greater than polyorder (2)
    window = max(3, window if window % 2 == 1 else window + 1)
    if window >= len(arr):
        return arr.copy()

    nan_mask = np.isnan(arr)
    if nan_mask.all():
        return arr.copy()

    indices = np.arange(len(arr))
    interp = np.interp(indices, indices[~nan_mask], arr[~nan_mask])
    smoothed = savgol_filter(interp, window_length=window, polyorder=2)
    smoothed[nan_mask] = np.nan
    return smoothed


def compute_spine_tilt(landmarks: np.ndarray) -> np.ndarray:
    """
    Per-frame spine tilt angle in degrees.

    Angle between the shoulder-midpoint → hip-midpoint vector and the
    downward vertical. Positive = leaning toward camera-right.

    Args:
        landmarks: shape (N, 33, 4)
    Returns:
        spine_tilt_deg: shape (N,), NaN for frames with no pose
    """
    l_sh = landmarks[:, _LEFT_SHOULDER, :2]
    r_sh = landmarks[:, _RIGHT_SHOULDER, :2]
    l_hp = landmarks[:, _LEFT_HIP, :2]
    r_hp = landmarks[:, _RIGHT_HIP, :2]

    sh_mid = (l_sh + r_sh) / 2.0
    hp_mid = (l_hp + r_hp) / 2.0

    dx = hp_mid[:, 0] - sh_mid[:, 0]
    dy = hp_mid[:, 1] - sh_mid[:, 1]  # positive = downward in image

    # arctan2(dx, dy): 0 means perfectly vertical, positive = leaning right
    angles_deg = np.degrees(np.arctan2(dx, dy))

    nan_mask = (
        np.isnan(l_sh[:, 0])
        | np.isnan(r_sh[:, 0])
        | np.isnan(l_hp[:, 0])
        | np.isnan(r_hp[:, 0])
    )
    angles_deg[nan_mask] = np.nan
    return angles_deg


def compute_head_displacement(
    landmarks: np.ndarray,
    address_frame: int = 0,
) -> np.ndarray:
    """
    Per-frame Euclidean displacement of NOSE from the address position.

    Args:
        landmarks: shape (N, 33, 4)
        address_frame: index of the address frame (default 0)
    Returns:
        displacement: shape (N,), NaN for frames with no pose
    """
    nose_xy = landmarks[:, _NOSE, :2]

    # Find the first valid frame at or after address_frame
    ref_idx = address_frame
    for i in range(address_frame, len(nose_xy)):
        if not np.isnan(nose_xy[i, 0]):
            ref_idx = i
            break

    address_pos = nose_xy[ref_idx]
    dx = nose_xy[:, 0] - address_pos[0]
    dy = nose_xy[:, 1] - address_pos[1]
    displacement = np.sqrt(dx**2 + dy**2)

    nan_mask = np.isnan(nose_xy[:, 0])
    displacement[nan_mask] = np.nan
    return displacement


def compute_wrist_speed(
    landmarks: np.ndarray,
    timestamps_ms: np.ndarray,
    smooth_window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-frame speed of left and right wrists (normalized units per second).

    Args:
        landmarks: shape (N, 33, 4)
        timestamps_ms: shape (N,)
        smooth_window: Savitzky-Golay window for position smoothing
    Returns:
        (left_speed, right_speed): each shape (N,), NaN for frames with no pose
    """
    dt_s = np.diff(timestamps_ms) / 1000.0

    def _speed(lm_idx: int) -> np.ndarray:
        pos = landmarks[:, lm_idx, :2].copy()
        pos[:, 0] = _smooth(pos[:, 0], smooth_window)
        pos[:, 1] = _smooth(pos[:, 1], smooth_window)

        speed = np.full(len(pos), np.nan)
        speed[0] = 0.0 if not np.isnan(pos[0, 0]) else np.nan

        for i in range(1, len(pos)):
            if dt_s[i - 1] > 0 and not np.isnan(pos[i, 0]) and not np.isnan(pos[i - 1, 0]):
                d = np.sqrt((pos[i, 0] - pos[i - 1, 0]) ** 2 + (pos[i, 1] - pos[i - 1, 1]) ** 2)
                speed[i] = d / dt_s[i - 1]
        return speed

    return _speed(_LEFT_WRIST), _speed(_RIGHT_WRIST)


def compute_tempo(
    left_wrist_speed: np.ndarray,
    right_wrist_speed: np.ndarray,
    landmarks: np.ndarray,
) -> Optional[TempoResult]:
    """
    Detect swing tempo from wrist kinematics.

    Algorithm:
      1. Compute combined (average) wrist speed.
      2. Find the global-max speed peak as a reference anchor.
      3. Top-of-backswing = the last speed trough before that anchor peak.
      4. Impact = the first qualifying speed peak AFTER top-of-backswing
         (constrains to the actual downswing, avoiding follow-through peaks).
      5. Takeaway = walk backwards from top-of-backswing using wrist-Y position:
         find the first frame where wrist_y >= top_y + 0.95*(resting_y - top_y),
         i.e. 95 % of the way back to the address height.

    Returns None if detection fails.
    """
    n = len(left_wrist_speed)
    if n < _MIN_FRAMES_FOR_TEMPO:
        return None

    # ── Step 1: combined wrist speed ──────────────────────────────────────
    combined_speed = np.full(n, np.nan)
    for i in range(n):
        vals = []
        if not np.isnan(left_wrist_speed[i]):
            vals.append(left_wrist_speed[i])
        if not np.isnan(right_wrist_speed[i]):
            vals.append(right_wrist_speed[i])
        if vals:
            combined_speed[i] = float(np.mean(vals))

    # NaN → 0 so find_peaks works; gaps won't create spurious peaks
    speed_filled = np.nan_to_num(combined_speed, nan=0.0)
    overall_max = float(speed_filled.max())
    if overall_max <= 0:
        return None

    # ── Step 2: find all prominent peaks globally ─────────────────────────
    prominence_threshold = overall_max * 0.20
    peaks, _ = find_peaks(speed_filled, prominence=prominence_threshold)

    logger.debug(
        "find_peaks: %d peaks found (prominence>=%.3f); top-5 by speed: %s",
        len(peaks),
        prominence_threshold,
        sorted(
            [(int(p), float(speed_filled[p])) for p in peaks],
            key=lambda x: -x[1],
        )[:5],
    )

    # ── Step 3: global-max peak as anchor for top-of-backswing ───────────
    if len(peaks) == 0:
        ref_peak = int(np.argmax(speed_filled))
        logger.debug("No peaks found; falling back to argmax → frame %d", ref_peak)
    else:
        ref_peak = int(sorted(peaks, key=lambda p: -speed_filled[p])[0])

    if ref_peak == 0:
        return None

    # ── Step 4: top-of-backswing = last speed trough before anchor ────────
    pre_ref = speed_filled[:ref_peak]
    if len(pre_ref) < 3:
        return None

    troughs, _ = find_peaks(-pre_ref, prominence=overall_max * 0.05)
    if len(troughs) > 0:
        top_of_backswing_frame = int(troughs[-1])
    else:
        top_of_backswing_frame = int(np.argmin(pre_ref))

    # ── Step 5: impact = first qualifying peak AFTER top-of-backswing ─────
    post_top_speed = speed_filled[top_of_backswing_frame:]
    if len(post_top_speed) < 2:
        return None

    post_max = float(post_top_speed.max())
    if post_max <= 0:
        return None

    post_peaks, _ = find_peaks(post_top_speed, prominence=post_max * 0.20)

    logger.debug(
        "Post-top peaks (abs frame): %s",
        [(int(p) + top_of_backswing_frame, float(post_top_speed[p])) for p in post_peaks],
    )

    if len(post_peaks) > 0:
        # First peak exceeding 50 % of the post-top maximum = downswing impact.
        # This prevents the algorithm from jumping to a later follow-through peak.
        qualifying = [p for p in post_peaks if post_top_speed[p] >= post_max * 0.50]
        if qualifying:
            impact_frame = top_of_backswing_frame + int(qualifying[0])
        else:
            # No peak clears the 50 % bar — pick the highest post-top peak.
            impact_frame = top_of_backswing_frame + int(
                sorted(post_peaks, key=lambda p: -post_top_speed[p])[0]
            )
    else:
        impact_frame = top_of_backswing_frame + int(np.argmax(post_top_speed))

    if impact_frame <= top_of_backswing_frame:
        return None

    # ── Step 6: takeaway via wrist-Y position threshold ───────────────────
    # In image coords y increases downward; wrists rise (y decreases) during
    # the backswing and are lowest (minimum y) at top-of-backswing.
    #
    # Walk backwards from top_of_backswing_frame toward frame 0.
    # Find the first frame where wrist_y >= threshold_y, where:
    #   threshold_y = top_y + 0.95 * (resting_y - top_y)
    # i.e. 95 % of the way back to the address (resting) height.
    left_y  = landmarks[:, _LEFT_WRIST,  1].copy()
    right_y = landmarks[:, _RIGHT_WRIST, 1].copy()

    wrist_y = np.full(n, np.nan)
    for i in range(n):
        vals = [v for v in [left_y[i], right_y[i]] if not np.isnan(v)]
        if vals:
            wrist_y[i] = float(np.mean(vals))

    valid_y = ~np.isnan(wrist_y)
    if valid_y.sum() < 2 or top_of_backswing_frame == 0:
        takeaway_frame = top_of_backswing_frame
    else:
        indices = np.arange(n)
        y_filled = np.interp(indices, indices[valid_y], wrist_y[valid_y])

        resting_y = float(y_filled[0])
        top_y     = float(y_filled[top_of_backswing_frame])

        if abs(resting_y - top_y) < 1e-4:
            # Wrist barely moved — cannot determine takeaway from position.
            takeaway_frame = top_of_backswing_frame
        else:
            threshold_y = top_y + 0.95 * (resting_y - top_y)

            takeaway_frame = top_of_backswing_frame  # fallback
            for i in range(top_of_backswing_frame - 1, -1, -1):
                if y_filled[i] >= threshold_y:
                    takeaway_frame = i
                    break

    logger.info(
        "Tempo: takeaway=%d, top-of-backswing=%d (speed=%.4f), impact=%d (speed=%.4f)",
        takeaway_frame,
        top_of_backswing_frame,
        float(speed_filled[top_of_backswing_frame]),
        impact_frame,
        float(speed_filled[impact_frame]),
    )

    backswing_frames = max(0, top_of_backswing_frame - takeaway_frame)
    downswing_frames = max(1, impact_frame - top_of_backswing_frame)
    tempo_ratio      = backswing_frames / downswing_frames if backswing_frames > 0 else 0.0

    return TempoResult(
        takeaway_frame=takeaway_frame,
        top_of_backswing_frame=top_of_backswing_frame,
        impact_frame=impact_frame,
        backswing_frames=backswing_frames,
        downswing_frames=downswing_frames,
        tempo_ratio=tempo_ratio,
    )


def compute_hip_shoulder_separation(
    landmarks: np.ndarray,
    timestamps_ms: np.ndarray,
    smooth_window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-frame horizontal velocity of hip midpoint vs shoulder midpoint.

    Args:
        landmarks: shape (N, 33, 4)
        timestamps_ms: shape (N,)
        smooth_window: Savitzky-Golay window for position smoothing
    Returns:
        (hip_mid_vx, shoulder_mid_vx): each shape (N,), NaN for frames with no pose
    """
    dt_s = np.diff(timestamps_ms) / 1000.0

    def _midpoint_vx(idx_a: int, idx_b: int) -> np.ndarray:
        mid_x = (landmarks[:, idx_a, 0] + landmarks[:, idx_b, 0]) / 2.0
        mid_x = _smooth(mid_x, smooth_window)

        vx = np.full(len(mid_x), np.nan)
        vx[0] = 0.0 if not np.isnan(mid_x[0]) else np.nan

        for i in range(1, len(mid_x)):
            if dt_s[i - 1] > 0 and not np.isnan(mid_x[i]) and not np.isnan(mid_x[i - 1]):
                vx[i] = (mid_x[i] - mid_x[i - 1]) / dt_s[i - 1]
        return vx

    hip_vx = _midpoint_vx(_LEFT_HIP, _RIGHT_HIP)
    shoulder_vx = _midpoint_vx(_LEFT_SHOULDER, _RIGHT_SHOULDER)
    return hip_vx, shoulder_vx


def analyze(
    csv_path: Path,
    fps: float,
    smooth_window: int = 5,
    address_frame: int = 0,
) -> KinematicReport:
    """
    Full kinematic analysis pipeline.

    Args:
        csv_path: Path to the landmark CSV produced by export_csv()
        fps: Video frame rate (stored as metadata; timing uses timestamps_ms)
        smooth_window: Savitzky-Golay window for velocity smoothing
        address_frame: Frame index of the address position (default 0)
    Returns:
        KinematicReport with all per-frame metrics
    """
    _, timestamps_ms, landmarks = load_landmarks_csv(csv_path)

    spine_tilt_deg = compute_spine_tilt(landmarks)
    head_displacement = compute_head_displacement(landmarks, address_frame)
    left_wrist_speed, right_wrist_speed = compute_wrist_speed(landmarks, timestamps_ms, smooth_window)
    tempo = compute_tempo(left_wrist_speed, right_wrist_speed, landmarks)
    hip_mid_vx, shoulder_mid_vx = compute_hip_shoulder_separation(landmarks, timestamps_ms, smooth_window)

    return KinematicReport(
        timestamps_ms=timestamps_ms,
        spine_tilt_deg=spine_tilt_deg,
        head_displacement=head_displacement,
        left_wrist_speed=left_wrist_speed,
        right_wrist_speed=right_wrist_speed,
        hip_mid_vx=hip_mid_vx,
        shoulder_mid_vx=shoulder_mid_vx,
        tempo=tempo,
        fps=fps,
    )
