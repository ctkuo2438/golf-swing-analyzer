from pathlib import Path

import numpy as np
import pytest
import cv2

from golf_analyzer.video_reader import VideoReader


def _make_test_video(path: Path, num_frames=5, width=64, height=48, fps=10.0):
    """Create a tiny synthetic MP4 for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (i * 20 % 256, 0, 0)  # vary blue channel per frame
        writer.write(frame)
    writer.release()
    return path


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        with VideoReader(Path("/nonexistent/file.mp4")):
            pass


def test_metadata(tmp_path):
    p = _make_test_video(tmp_path / "test.mp4", num_frames=10, width=64, height=48, fps=10.0)
    with VideoReader(p) as reader:
        assert reader.width == 64
        assert reader.height == 48
        assert reader.fps == pytest.approx(10.0, abs=0.5)


def test_frame_iteration(tmp_path):
    p = _make_test_video(tmp_path / "test.mp4", num_frames=5)
    frames = []
    with VideoReader(p) as reader:
        for idx, ts, frame in reader.frames():
            frames.append((idx, ts, frame.shape))
    assert len(frames) == 5
    assert frames[0][0] == 0  # first frame index
    assert frames[4][0] == 4  # last frame index
    assert frames[0][2] == (48, 64, 3)  # height x width x channels


def test_require_context_manager():
    reader = VideoReader(Path("dummy.mp4"))
    with pytest.raises(RuntimeError):
        reader.fps
