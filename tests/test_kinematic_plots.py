"""Tests for kinematic_plots module — verify PNG files are created."""
from __future__ import annotations

import numpy as np
import pytest

from golf_analyzer.kinematics import KinematicReport, TempoResult
from golf_analyzer.kinematic_plots import (
    plot_head_stability,
    plot_hip_shoulder_separation,
    plot_spine_tilt,
    plot_summary,
    plot_wrist_speed,
)


@pytest.fixture
def mock_report():
    n = 20
    ts = np.arange(n, dtype=np.float64) * 33.3
    zeros = np.zeros(n)
    tempo = TempoResult(
        takeaway_frame=3,
        top_of_backswing_frame=8,
        impact_frame=14,
        backswing_frames=5,
        downswing_frames=6,
        tempo_ratio=5 / 6,
    )
    return KinematicReport(
        timestamps_ms=ts,
        spine_tilt_deg=zeros.copy(),
        head_displacement=zeros.copy(),
        left_wrist_speed=zeros.copy(),
        right_wrist_speed=zeros.copy(),
        hip_mid_vx=zeros.copy(),
        shoulder_mid_vx=zeros.copy(),
        tempo=tempo,
        fps=30.0,
    )


def test_plot_spine_tilt_creates_file(tmp_path, mock_report):
    out = tmp_path / "spine_tilt.png"
    plot_spine_tilt(mock_report.timestamps_ms, mock_report.spine_tilt_deg, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_head_stability_creates_file(tmp_path, mock_report):
    out = tmp_path / "head.png"
    plot_head_stability(mock_report.timestamps_ms, mock_report.head_displacement, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_wrist_speed_with_tempo(tmp_path, mock_report):
    out = tmp_path / "wrist.png"
    plot_wrist_speed(
        mock_report.timestamps_ms,
        mock_report.left_wrist_speed,
        mock_report.right_wrist_speed,
        mock_report.tempo,
        out,
    )
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_wrist_speed_without_tempo(tmp_path, mock_report):
    out = tmp_path / "wrist_no_tempo.png"
    plot_wrist_speed(
        mock_report.timestamps_ms,
        mock_report.left_wrist_speed,
        mock_report.right_wrist_speed,
        None,
        out,
    )
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_hip_shoulder_separation_creates_file(tmp_path, mock_report):
    out = tmp_path / "hip_shoulder.png"
    plot_hip_shoulder_separation(
        mock_report.timestamps_ms,
        mock_report.hip_mid_vx,
        mock_report.shoulder_mid_vx,
        out,
    )
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_summary_creates_all_files(tmp_path, mock_report):
    plot_summary(mock_report, tmp_path)
    expected_files = [
        "spine_tilt.png",
        "head_stability.png",
        "wrist_speed.png",
        "hip_shoulder_separation.png",
        "kinematic_summary.png",
    ]
    for name in expected_files:
        path = tmp_path / name
        assert path.exists(), f"Missing expected file: {name}"
        assert path.stat().st_size > 0, f"Empty file: {name}"


def test_plot_summary_with_nan_values(tmp_path):
    """Summary should not crash when some frames have NaN metrics."""
    n = 20
    ts = np.arange(n, dtype=np.float64) * 33.3
    data = np.zeros(n)
    data[5:8] = np.nan

    report = KinematicReport(
        timestamps_ms=ts,
        spine_tilt_deg=data.copy(),
        head_displacement=data.copy(),
        left_wrist_speed=data.copy(),
        right_wrist_speed=data.copy(),
        hip_mid_vx=data.copy(),
        shoulder_mid_vx=data.copy(),
        tempo=None,
        fps=30.0,
    )
    plot_summary(report, tmp_path)
    assert (tmp_path / "kinematic_summary.png").exists()
