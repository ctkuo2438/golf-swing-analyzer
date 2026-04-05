import numpy as np
import pytest

from golf_analyzer.video_writer import VideoWriter


def test_writer_creates_file(tmp_path):
    out = tmp_path / "out.mp4"
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    with VideoWriter(out, fps=10.0, width=64, height=48) as writer:
        writer.write(frame)
        writer.write(frame)

    assert writer.output_path is not None
    assert writer.output_path.exists()
    assert writer.output_path.stat().st_size > 0


def test_writer_requires_context_manager(tmp_path):
    writer = VideoWriter(tmp_path / "out.mp4", fps=10.0, width=64, height=48)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        writer.write(frame)


def test_writer_creates_output_dir(tmp_path):
    out = tmp_path / "nested" / "dir" / "out.mp4"
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    with VideoWriter(out, fps=10.0, width=64, height=48) as writer:
        writer.write(frame)

    assert writer.output_path.parent.exists()
