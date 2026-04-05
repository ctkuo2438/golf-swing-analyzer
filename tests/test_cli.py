from pathlib import Path

import pytest

from golf_analyzer.cli import parse_args


def test_defaults(tmp_path):
    p = tmp_path / "swing.mp4"
    p.touch()
    args = parse_args([str(p)])
    assert args.input_path == p
    assert args.output_dir == Path("output")
    assert args.min_detection_confidence == 0.5
    assert args.min_tracking_confidence == 0.5
    assert args.no_video is False


def test_custom_flags(tmp_path):
    p = tmp_path / "swing.mp4"
    p.touch()
    out = tmp_path / "results"
    args = parse_args([
        str(p),
        "--output-dir", str(out),
        "--min-detection-confidence", "0.7",
        "--min-tracking-confidence", "0.8",
        "--no-video",
    ])
    assert args.output_dir == out
    assert args.min_detection_confidence == pytest.approx(0.7)
    assert args.min_tracking_confidence == pytest.approx(0.8)
    assert args.no_video is True


def test_analyze_flag_defaults(tmp_path):
    p = tmp_path / "swing.mp4"
    p.touch()
    args = parse_args([str(p)])
    assert args.analyze is False
    assert args.address_frame == 0


def test_analyze_flag_set(tmp_path):
    p = tmp_path / "swing.mp4"
    p.touch()
    args = parse_args([str(p), "--analyze"])
    assert args.analyze is True


def test_address_frame_custom(tmp_path):
    p = tmp_path / "swing.mp4"
    p.touch()
    args = parse_args([str(p), "--analyze", "--address-frame", "5"])
    assert args.address_frame == 5
