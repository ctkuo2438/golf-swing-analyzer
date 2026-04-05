import numpy as np
import pytest

from golf_analyzer.pose_estimator import FrameResult, Landmark, PoseEstimator, LANDMARK_NAMES


def test_landmark_names_count():
    assert len(LANDMARK_NAMES) == 33


def test_landmark_frozen():
    lm = Landmark(name="NOSE", x=0.5, y=0.3, z=-0.1, visibility=0.99)
    with pytest.raises(Exception):
        lm.x = 1.0  # frozen dataclass


def test_frame_result_no_pose():
    """A plain grey frame should produce None landmarks (no person detected)."""
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    with PoseEstimator() as estimator:
        result = estimator.estimate(0, 0.0, frame)
    assert isinstance(result, FrameResult)
    assert result.frame_index == 0
    assert result.landmarks is None  # grey frame has no person


def test_frame_result_fields():
    fr = FrameResult(frame_index=5, timestamp_ms=166.7, landmarks=None)
    assert fr.frame_index == 5
    assert fr.timestamp_ms == pytest.approx(166.7)
    assert fr.landmarks is None


def test_landmark_count_when_detected(sample_landmarks):
    """If landmarks are provided, there must be exactly 33."""
    assert len(sample_landmarks) == 33
    assert all(isinstance(lm, Landmark) for lm in sample_landmarks)
