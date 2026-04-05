"""Unit tests for the kinematics module."""
from __future__ import annotations

import csv
import numpy as np
import pytest

from golf_analyzer.kinematics import (
    KinematicReport,
    TempoResult,
    analyze,
    compute_head_displacement,
    compute_hip_shoulder_separation,
    compute_spine_tilt,
    compute_tempo,
    compute_wrist_speed,
    load_landmarks_csv,
)

# BlazePose landmark indices
_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24
_LEFT_WRIST = 15
_RIGHT_WRIST = 16


def _make_landmarks(n: int = 10) -> np.ndarray:
    """All-zero landmarks array of shape (n, 33, 4); no NaN."""
    return np.zeros((n, 33, 4), dtype=np.float64)


def _make_timestamps(n: int = 10, fps: float = 30.0) -> np.ndarray:
    """Evenly-spaced timestamps at the given fps."""
    dt_ms = 1000.0 / fps
    return np.arange(n, dtype=np.float64) * dt_ms


# ── spine tilt ────────────────────────────────────────────────────────────────

class TestComputeSpineTilt:
    def test_vertical_spine_zero_tilt(self):
        lm = _make_landmarks(5)
        # Shoulders directly above hips (same x, different y)
        lm[:, _LEFT_SHOULDER] = [0.4, 0.3, 0.0, 1.0]
        lm[:, _RIGHT_SHOULDER] = [0.6, 0.3, 0.0, 1.0]
        lm[:, _LEFT_HIP] = [0.4, 0.6, 0.0, 1.0]
        lm[:, _RIGHT_HIP] = [0.6, 0.6, 0.0, 1.0]

        tilt = compute_spine_tilt(lm)
        np.testing.assert_allclose(tilt, 0.0, atol=1e-6)

    def test_tilt_45_degrees(self):
        lm = _make_landmarks(3)
        # shoulder mid at (0.5, 0.3), hip mid at (0.6, 0.4) → dx=0.1, dy=0.1 → 45°
        lm[:, _LEFT_SHOULDER] = [0.5, 0.3, 0.0, 1.0]
        lm[:, _RIGHT_SHOULDER] = [0.5, 0.3, 0.0, 1.0]
        lm[:, _LEFT_HIP] = [0.6, 0.4, 0.0, 1.0]
        lm[:, _RIGHT_HIP] = [0.6, 0.4, 0.0, 1.0]

        tilt = compute_spine_tilt(lm)
        np.testing.assert_allclose(tilt, 45.0, atol=1e-6)

    def test_negative_tilt(self):
        lm = _make_landmarks(2)
        # hip mid to the left of shoulder mid → negative angle
        lm[:, _LEFT_SHOULDER] = [0.5, 0.3, 0.0, 1.0]
        lm[:, _RIGHT_SHOULDER] = [0.5, 0.3, 0.0, 1.0]
        lm[:, _LEFT_HIP] = [0.4, 0.4, 0.0, 1.0]
        lm[:, _RIGHT_HIP] = [0.4, 0.4, 0.0, 1.0]

        tilt = compute_spine_tilt(lm)
        assert (tilt < 0).all()

    def test_nan_when_landmark_missing(self):
        lm = _make_landmarks(4)
        lm[:, _LEFT_SHOULDER] = [0.4, 0.3, 0.0, 1.0]
        lm[:, _RIGHT_SHOULDER] = [0.6, 0.3, 0.0, 1.0]
        lm[:, _LEFT_HIP] = [0.4, 0.6, 0.0, 1.0]
        lm[:, _RIGHT_HIP] = [0.6, 0.6, 0.0, 1.0]
        lm[2, _LEFT_SHOULDER] = np.nan  # frame 2: no pose

        tilt = compute_spine_tilt(lm)
        assert np.isnan(tilt[2])
        assert not np.isnan(tilt[0])


# ── head displacement ─────────────────────────────────────────────────────────

class TestComputeHeadDisplacement:
    def test_stationary_nose_zero_displacement(self):
        lm = _make_landmarks(5)
        lm[:, _NOSE] = [0.5, 0.2, 0.0, 1.0]

        disp = compute_head_displacement(lm)
        np.testing.assert_allclose(disp, 0.0, atol=1e-10)

    def test_known_displacement(self):
        lm = _make_landmarks(3)
        lm[0, _NOSE] = [0.0, 0.0, 0.0, 1.0]
        lm[1, _NOSE] = [0.3, 0.4, 0.0, 1.0]  # 0.5 away from origin
        lm[2, _NOSE] = [0.0, 0.0, 0.0, 1.0]  # back to address

        disp = compute_head_displacement(lm)
        assert disp[0] == pytest.approx(0.0)
        assert disp[1] == pytest.approx(0.5, rel=1e-5)
        assert disp[2] == pytest.approx(0.0)

    def test_nan_frames(self):
        lm = _make_landmarks(4)
        lm[:, _NOSE] = [0.5, 0.2, 0.0, 1.0]
        lm[3, _NOSE] = np.nan

        disp = compute_head_displacement(lm)
        assert not np.isnan(disp[0])
        assert np.isnan(disp[3])

    def test_custom_address_frame(self):
        lm = _make_landmarks(4)
        lm[0, _NOSE] = [0.0, 0.0, 0.0, 1.0]
        lm[1, _NOSE] = [0.3, 0.4, 0.0, 1.0]  # this is the address frame
        lm[2, _NOSE] = [0.3, 0.4, 0.0, 1.0]  # same as address → 0
        lm[3, _NOSE] = [0.6, 0.8, 0.0, 1.0]  # 0.5 away from frame 1

        disp = compute_head_displacement(lm, address_frame=1)
        assert disp[1] == pytest.approx(0.0)
        assert disp[2] == pytest.approx(0.0)
        assert disp[3] == pytest.approx(0.5, rel=1e-5)


# ── wrist speed ───────────────────────────────────────────────────────────────

class TestComputeWristSpeed:
    def test_stationary_wrist_zero_speed(self):
        n = 10
        lm = _make_landmarks(n)
        lm[:, _LEFT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        lm[:, _RIGHT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        ts = _make_timestamps(n)

        left, right = compute_wrist_speed(lm, ts, smooth_window=3)
        assert left[0] == pytest.approx(0.0)
        assert right[0] == pytest.approx(0.0)
        np.testing.assert_allclose(left[1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(right[1:], 0.0, atol=1e-6)

    def test_no_inf_in_valid_frames(self):
        n = 10
        lm = _make_landmarks(n)
        lm[:, _LEFT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        lm[:, _RIGHT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        lm[4, _LEFT_WRIST] = np.nan  # one missing frame
        ts = _make_timestamps(n)

        left, _ = compute_wrist_speed(lm, ts, smooth_window=3)
        valid = left[~np.isnan(left)]
        assert not np.any(np.isinf(valid))

    def test_returns_nan_for_missing_frames(self):
        n = 5
        lm = _make_landmarks(n)
        lm[:, _LEFT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        lm[:, _RIGHT_WRIST] = [0.5, 0.5, 0.0, 1.0]
        # entire landmarks row is NaN → wrist NaN
        lm[2] = np.nan
        ts = _make_timestamps(n)

        left, right = compute_wrist_speed(lm, ts, smooth_window=3)
        # At least one of the frames near the gap should be NaN (smoothing restores mask)
        assert np.isnan(left[2]) or np.isnan(right[2])


# ── tempo ─────────────────────────────────────────────────────────────────────

class TestComputeTempo:
    def test_returns_none_for_short_sequences(self):
        lm = _make_landmarks(5)
        speed = np.zeros(5)
        assert compute_tempo(speed, speed, lm) is None

    def test_known_swing_pattern(self):
        """
        Realistic synthetic swing:
          - Low-speed backswing (frames 0-20)
          - Near-zero speed at top of backswing (~frame 22)
          - Gaussian impact peak at frame 45
          - Tail-off after impact
        Wrist Y decreases (wrist rises) from frame 3 to 22 to enable
        gradient-based takeaway detection.
        Impact must be detected at the Gaussian peak; backswing top before it.
        """
        n = 80
        lm = _make_landmarks(n)

        # Wrist Y: constant at address, drops linearly through backswing (past the
        # trough ~frame 27), then levels off.  Descent must still be active at
        # top_of_backswing so the gradient-based takeaway can look backwards.
        wrist_y_vals = np.full(n, 0.7)
        for i in range(3, 40):
            wrist_y_vals[i] = 0.7 - 0.4 * (i - 3) / 37.0
        wrist_y_vals[40:] = 0.3

        for i in range(n):
            lm[i, _LEFT_WRIST]  = [0.5, wrist_y_vals[i], 0.0, 1.0]
            lm[i, _RIGHT_WRIST] = [0.5, wrist_y_vals[i], 0.0, 1.0]

        # Small backswing hump (frames 5-15), valley at ~22, big impact peak at 45
        speed = np.zeros(n)
        for i in range(n):
            speed[i] = (
                0.2 * np.exp(-0.5 * ((i - 10) / 4) ** 2)   # backswing
                + 1.0 * np.exp(-0.5 * ((i - 45) / 4) ** 2)  # impact
            )

        result = compute_tempo(speed, speed, lm)
        assert result is not None
        # Impact must land at the dominant peak (frame 45 ± a few frames)
        assert abs(result.impact_frame - 45) <= 3, f"impact_frame={result.impact_frame}"
        # Takeaway must be before top-of-backswing, which must be before impact
        assert result.takeaway_frame <= result.top_of_backswing_frame < result.impact_frame
        # Takeaway detected in the rising wrist-Y region (before frame 20)
        assert result.takeaway_frame < 20, f"takeaway_frame={result.takeaway_frame}"
        # Tempo ratio must be positive (backswing_frames > 0)
        assert result.tempo_ratio > 0

    def test_picks_highest_speed_peak_as_impact(self):
        """
        When multiple peaks exist, impact is the highest-speed peak.
        The real-data bug was: a later follow-through peak had higher speed
        than the actual impact and was chosen instead.  Corrected behaviour:
        the peak with the maximum speed IS impact regardless of position.

        This test places the tallest peak at frame 50 (height 1.0) and a
        smaller peak at frame 20 (height 0.5).  Impact must be at frame 50.
        """
        n = 80
        lm = _make_landmarks(n)
        for i in range(n):
            lm[i, _LEFT_WRIST]  = [0.5, 0.5, 0.0, 1.0]
            lm[i, _RIGHT_WRIST] = [0.5, 0.5, 0.0, 1.0]

        speed = np.zeros(n)
        for i in range(n):
            speed[i] = (
                0.5 * np.exp(-0.5 * ((i - 20) / 3) ** 2)   # smaller earlier peak
                + 1.0 * np.exp(-0.5 * ((i - 50) / 4) ** 2)  # dominant impact peak
            )

        result = compute_tempo(speed, speed, lm)
        assert result is not None
        # Must pick the highest-speed peak, not the first peak
        assert abs(result.impact_frame - 50) <= 3, (
            f"Expected impact near frame 50 (highest speed), got {result.impact_frame}"
        )
        assert result.takeaway_frame <= result.top_of_backswing_frame < result.impact_frame

    def test_takeaway_detection(self):
        """
        Takeaway is detected via wrist-Y gradient (wrist rising = y decreasing).

        Speed profile:
          - Backswing hump centred at frame 15 (height 0.3)
          - Trough ~ frame 25 (top-of-backswing)
          - Impact peak at frame 50 (height 1.0)

        Wrist Y decreases from frame 5 to ~25 (wrist rising during backswing).
        Walking backwards from top-of-backswing, the inflection is at frame 5,
        so takeaway must be detected before frame 15.
        """
        n = 80
        lm = _make_landmarks(n)

        # Wrist Y: constant at address, drops through backswing (past the trough
        # ~frame 32), then levels off.  Descent must still be active at
        # top_of_backswing so the gradient-based takeaway can look backwards.
        wrist_y_vals = np.full(n, 0.7)
        for i in range(5, 45):
            wrist_y_vals[i] = 0.7 - 0.4 * (i - 5) / 40.0
        wrist_y_vals[45:] = 0.3

        for i in range(n):
            lm[i, _LEFT_WRIST]  = [0.5, wrist_y_vals[i], 0.0, 1.0]
            lm[i, _RIGHT_WRIST] = [0.5, wrist_y_vals[i], 0.0, 1.0]

        speed = np.zeros(n)
        for i in range(n):
            speed[i] = (
                0.3 * np.exp(-0.5 * ((i - 15) / 4) ** 2)   # backswing hump
                + 1.0 * np.exp(-0.5 * ((i - 50) / 4) ** 2)  # impact peak
            )

        result = compute_tempo(speed, speed, lm)
        assert result is not None
        # Structural ordering
        assert result.takeaway_frame < result.top_of_backswing_frame < result.impact_frame
        # Takeaway is in the rising wrist-Y region, before the backswing speed peak
        assert result.takeaway_frame < 15, f"takeaway_frame={result.takeaway_frame}"
        # backswing_frames is derived correctly
        assert result.backswing_frames == result.top_of_backswing_frame - result.takeaway_frame

    def test_tempo_result_fields(self):
        """Verify all TempoResult fields are internally consistent."""
        n = 80
        lm = _make_landmarks(n)
        for i in range(n):
            lm[i, _LEFT_WRIST]  = [0.5, 0.5, 0.0, 1.0]
            lm[i, _RIGHT_WRIST] = [0.5, 0.5, 0.0, 1.0]

        speed = np.zeros(n)
        for i in range(n):
            speed[i] = (
                0.2 * np.exp(-0.5 * ((i - 20) / 4) ** 2)   # backswing hump
                + 1.0 * np.exp(-0.5 * ((i - 55) / 5) ** 2)  # impact peak
            )

        result = compute_tempo(speed, speed, lm)
        assert result is not None
        assert result.takeaway_frame >= 0
        assert result.takeaway_frame <= result.top_of_backswing_frame
        assert result.top_of_backswing_frame < result.impact_frame
        assert result.backswing_frames == result.top_of_backswing_frame - result.takeaway_frame
        assert result.downswing_frames == result.impact_frame - result.top_of_backswing_frame
        assert result.tempo_ratio == pytest.approx(
            result.backswing_frames / result.downswing_frames
            if result.downswing_frames > 0 else 0.0
        )


# ── CSV loading ───────────────────────────────────────────────────────────────

class TestLoadLandmarksCsv:
    def test_round_trip(self, tmp_path):
        from golf_analyzer.pose_estimator import LANDMARK_NAMES

        header = ["frame_index", "timestamp_ms"]
        for name in LANDMARK_NAMES:
            header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]

        csv_path = tmp_path / "test.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow([0, 0.0] + [0.5, 0.5, 0.0, 1.0] * 33)
            writer.writerow([1, 33.3] + [""] * (33 * 4))

        _, ts, lm = load_landmarks_csv(csv_path)
        assert len(ts) == 2
        assert ts[0] == pytest.approx(0.0)
        assert ts[1] == pytest.approx(33.3)
        assert lm[0, 0, 0] == pytest.approx(0.5)
        assert np.all(np.isnan(lm[1]))

    def test_all_nan_for_no_pose_frames(self, tmp_path):
        from golf_analyzer.pose_estimator import LANDMARK_NAMES

        header = ["frame_index", "timestamp_ms"]
        for name in LANDMARK_NAMES:
            header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]

        csv_path = tmp_path / "nan.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerow([0, 0.0] + [""] * (33 * 4))

        _, _, lm = load_landmarks_csv(csv_path)
        assert np.all(np.isnan(lm[0]))


# ── hip-shoulder separation ───────────────────────────────────────────────────

class TestComputeHipShoulderSeparation:
    def test_stationary_zero_velocity(self):
        n = 10
        lm = _make_landmarks(n)
        lm[:, _LEFT_HIP] = [0.4, 0.7, 0.0, 1.0]
        lm[:, _RIGHT_HIP] = [0.6, 0.7, 0.0, 1.0]
        lm[:, _LEFT_SHOULDER] = [0.4, 0.3, 0.0, 1.0]
        lm[:, _RIGHT_SHOULDER] = [0.6, 0.3, 0.0, 1.0]
        ts = _make_timestamps(n)

        hip_vx, shoulder_vx = compute_hip_shoulder_separation(lm, ts, smooth_window=3)
        np.testing.assert_allclose(hip_vx[1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(shoulder_vx[1:], 0.0, atol=1e-6)


# ── full pipeline ─────────────────────────────────────────────────────────────

class TestAnalyzePipeline:
    def test_full_pipeline(self, tmp_path):
        from golf_analyzer.pose_estimator import LANDMARK_NAMES

        header = ["frame_index", "timestamp_ms"]
        for name in LANDMARK_NAMES:
            header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]

        csv_path = tmp_path / "swing.csv"
        n_frames = 30
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i in range(n_frames):
                writer.writerow([i, i * 33.3] + [0.5, 0.5, 0.0, 1.0] * 33)

        report = analyze(csv_path, fps=30.0)
        assert isinstance(report, KinematicReport)
        assert len(report.timestamps_ms) == n_frames
        assert len(report.spine_tilt_deg) == n_frames
        assert len(report.head_displacement) == n_frames
        assert len(report.left_wrist_speed) == n_frames
        assert len(report.right_wrist_speed) == n_frames
        assert report.fps == pytest.approx(30.0)

    def test_pipeline_with_missing_frames(self, tmp_path):
        from golf_analyzer.pose_estimator import LANDMARK_NAMES

        header = ["frame_index", "timestamp_ms"]
        for name in LANDMARK_NAMES:
            header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]

        csv_path = tmp_path / "sparse.csv"
        n_frames = 20
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i in range(n_frames):
                if i % 5 == 0:
                    writer.writerow([i, i * 33.3] + [""] * (33 * 4))
                else:
                    writer.writerow([i, i * 33.3] + [0.5, 0.5, 0.0, 1.0] * 33)

        # Should not raise despite NaN frames
        report = analyze(csv_path, fps=30.0)
        assert len(report.timestamps_ms) == n_frames
