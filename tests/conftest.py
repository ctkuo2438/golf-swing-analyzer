import numpy as np
import pytest

from golf_analyzer.pose_estimator import FrameResult, Landmark, LANDMARK_NAMES


@pytest.fixture
def sample_frame():
    """640x480 BGR frame filled with a neutral grey."""
    return np.full((480, 640, 3), 128, dtype=np.uint8)


@pytest.fixture
def sample_landmarks():
    """33 mock Landmark objects with plausible values."""
    return [
        Landmark(name=name, x=0.5, y=0.5, z=0.0, visibility=0.99)
        for name in LANDMARK_NAMES
    ]


@pytest.fixture
def sample_frame_results(sample_landmarks):
    """3 FrameResult objects: 2 with landmarks, 1 without."""
    return [
        FrameResult(frame_index=0, timestamp_ms=0.0, landmarks=sample_landmarks),
        FrameResult(frame_index=1, timestamp_ms=33.3, landmarks=None),
        FrameResult(frame_index=2, timestamp_ms=66.7, landmarks=sample_landmarks),
    ]
