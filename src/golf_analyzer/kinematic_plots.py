"""
Matplotlib time-series plots for golf swing kinematic analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt

from golf_analyzer.kinematics import KinematicReport, TempoResult


def _seconds(timestamps_ms: np.ndarray) -> np.ndarray:
    return (timestamps_ms - timestamps_ms[0]) / 1000.0


def plot_spine_tilt(
    timestamps_ms: np.ndarray,
    spine_tilt_deg: np.ndarray,
    output_path: Path,
) -> None:
    """Line plot of spine tilt angle over time."""
    t = _seconds(timestamps_ms)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, spine_tilt_deg, color="steelblue", linewidth=1.5, label="Spine tilt")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--", label="Vertical")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (degrees)")
    ax.set_title("Spine Tilt Angle (Anterior Trunk Lean)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_head_stability(
    timestamps_ms: np.ndarray,
    head_displacement: np.ndarray,
    output_path: Path,
) -> None:
    """Line plot of head (nose) displacement from address position."""
    t = _seconds(timestamps_ms)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, head_displacement, color="darkorange", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (normalized units)")
    ax.set_title("Head Stability (Nose Displacement from Address)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_wrist_speed(
    timestamps_ms: np.ndarray,
    left_wrist_speed: np.ndarray,
    right_wrist_speed: np.ndarray,
    tempo: Optional[TempoResult],
    output_path: Path,
) -> None:
    """Dual line plot of wrist speeds with optional tempo markers."""
    t = _seconds(timestamps_ms)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, left_wrist_speed, color="royalblue", linewidth=1.5, label="Left wrist")
    ax.plot(t, right_wrist_speed, color="tomato", linewidth=1.5, label="Right wrist")

    if tempo is not None:
        t_top = t[tempo.top_of_backswing_frame]
        t_impact = t[tempo.impact_frame]
        ax.axvline(
            t_top, color="purple", linewidth=1.2, linestyle="--",
            label=f"Top of backswing ({t_top:.2f}s)",
        )
        ax.axvline(
            t_impact, color="green", linewidth=1.2, linestyle="--",
            label=f"Impact ({t_impact:.2f}s)",
        )
        ax.set_title(
            f"Wrist Speed — Tempo {tempo.tempo_ratio:.2f}:1 "
            f"(BS: {tempo.backswing_frames} frames / DS: {tempo.downswing_frames} frames)"
        )
    else:
        ax.set_title("Wrist Speed")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (norm. units / s)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_hip_shoulder_separation(
    timestamps_ms: np.ndarray,
    hip_mid_vx: np.ndarray,
    shoulder_mid_vx: np.ndarray,
    output_path: Path,
) -> None:
    """Overlaid horizontal velocity of hip and shoulder midpoints."""
    t = _seconds(timestamps_ms)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, hip_mid_vx, color="seagreen", linewidth=1.5, label="Hip midpoint")
    ax.plot(t, shoulder_mid_vx, color="mediumpurple", linewidth=1.5, label="Shoulder midpoint")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Horizontal velocity (norm. units / s)")
    ax.set_title("Hip-Shoulder Separation Rate (Horizontal Velocities)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_summary(report: KinematicReport, output_dir: Path) -> None:
    """
    Generate all four individual plots plus a 2×2 summary figure.

    Saves:
        spine_tilt.png
        head_stability.png
        wrist_speed.png
        hip_shoulder_separation.png
        kinematic_summary.png
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    t = report.timestamps_ms

    plot_spine_tilt(t, report.spine_tilt_deg, output_dir / "spine_tilt.png")
    plot_head_stability(t, report.head_displacement, output_dir / "head_stability.png")
    plot_wrist_speed(
        t, report.left_wrist_speed, report.right_wrist_speed,
        report.tempo, output_dir / "wrist_speed.png",
    )
    plot_hip_shoulder_separation(
        t, report.hip_mid_vx, report.shoulder_mid_vx,
        output_dir / "hip_shoulder_separation.png",
    )

    # 2×2 summary figure
    t_s = _seconds(t)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    axes[0, 0].plot(t_s, report.spine_tilt_deg, color="steelblue", linewidth=1.2)
    axes[0, 0].axhline(0, color="grey", linewidth=0.8, linestyle="--")
    axes[0, 0].set_title("Spine Tilt (degrees)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t_s, report.head_displacement, color="darkorange", linewidth=1.2)
    axes[0, 1].set_title("Head Stability (norm. units)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t_s, report.left_wrist_speed, color="royalblue", linewidth=1.2, label="Left")
    axes[1, 0].plot(t_s, report.right_wrist_speed, color="tomato", linewidth=1.2, label="Right")
    if report.tempo is not None:
        axes[1, 0].axvline(t_s[report.tempo.top_of_backswing_frame], color="purple", linewidth=1.0, linestyle="--")
        axes[1, 0].axvline(t_s[report.tempo.impact_frame], color="green", linewidth=1.0, linestyle="--")
        axes[1, 0].set_title(f"Wrist Speed (tempo {report.tempo.tempo_ratio:.2f}:1)")
    else:
        axes[1, 0].set_title("Wrist Speed (norm. units/s)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_s, report.hip_mid_vx, color="seagreen", linewidth=1.2, label="Hip")
    axes[1, 1].plot(t_s, report.shoulder_mid_vx, color="mediumpurple", linewidth=1.2, label="Shoulder")
    axes[1, 1].axhline(0, color="grey", linewidth=0.8, linestyle="--")
    axes[1, 1].set_title("Hip-Shoulder Separation (vx)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Golf Swing Kinematic Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "kinematic_summary.png", dpi=150)
    plt.close(fig)
