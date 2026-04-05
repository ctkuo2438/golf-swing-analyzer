import numpy as np
import pytest

from golf_analyzer.overlay import draw_skeleton
from golf_analyzer.pose_estimator import Landmark, LANDMARK_NAMES


def _make_landmarks(visibility=0.99):
    return [
        Landmark(name=name, x=0.5, y=0.5, z=0.0, visibility=visibility)
        for name in LANDMARK_NAMES
    ]


def test_returns_new_array(sample_frame, sample_landmarks):
    out = draw_skeleton(sample_frame, sample_landmarks, 640, 480)
    assert out is not sample_frame


def test_output_shape_preserved(sample_frame, sample_landmarks):
    out = draw_skeleton(sample_frame, sample_landmarks, 640, 480)
    assert out.shape == sample_frame.shape


def test_output_differs_from_input(sample_frame, sample_landmarks):
    """Drawing on the frame should change at least some pixels."""
    out = draw_skeleton(sample_frame, sample_landmarks, 640, 480)
    assert not np.array_equal(out, sample_frame)


def test_low_visibility_landmarks_skipped(sample_frame):
    """Landmarks with visibility < 0.5 should not be drawn (output matches input closely)."""
    invisible = [
        Landmark(name=name, x=0.5, y=0.5, z=0.0, visibility=0.1)
        for name in LANDMARK_NAMES
    ]
    out = draw_skeleton(sample_frame, invisible, 640, 480)
    # With no visible landmarks, no drawing should occur → arrays should be equal
    assert np.array_equal(out, sample_frame)


def test_empty_landmark_list(sample_frame):
    out = draw_skeleton(sample_frame, [], 640, 480)
    assert np.array_equal(out, sample_frame)
