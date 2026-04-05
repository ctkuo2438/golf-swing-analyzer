from typing import List

import cv2
import numpy as np

from golf_analyzer.pose_estimator import Landmark, POSE_CONNECTIONS, LANDMARK_NAMES

_CONNECTION_COLOR = (255, 255, 0)   # yellow
_ARM_COLOR = (255, 100, 0)          # blue-ish
_LEG_COLOR = (0, 100, 255)          # red-ish
_FACE_COLOR = (200, 200, 200)       # grey

_ARM_LANDMARKS = {
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX",
    "LEFT_THUMB", "RIGHT_THUMB",
}
_LEG_LANDMARKS = {
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
}

_MIN_VISIBILITY = 0.5


def _landmark_color(name: str) -> tuple:
    if name in _ARM_LANDMARKS:
        return _ARM_COLOR
    if name in _LEG_LANDMARKS:
        return _LEG_COLOR
    return _FACE_COLOR


def draw_skeleton(
    frame: np.ndarray,
    landmarks: List[Landmark],
    width: int,
    height: int,
) -> np.ndarray:
    """
    Return a new frame with pose skeleton drawn on it.

    Landmarks with visibility < 0.5 are skipped.
    """
    out = frame.copy()

    # Build pixel coordinate map for visible landmarks
    # Ex: x=0.6, y=0.3, the video is 720×1280, then the pixel coordinate will be (0.6*720, 0.3*1280) = (432, 384)
    px: dict[int, tuple[int, int]] = {}
    for i, lm in enumerate(landmarks):
        if lm.visibility >= _MIN_VISIBILITY:
            px[i] = (int(lm.x * width), int(lm.y * height))

    # Draw connections
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in px and end_idx in px:
            cv2.line(out, px[start_idx], px[end_idx], _CONNECTION_COLOR, 2, cv2.LINE_AA)

    # Draw landmark circles
    for i, lm in enumerate(landmarks):
        if i in px:
            color = _landmark_color(lm.name)
            cv2.circle(out, px[i], 4, color, -1, cv2.LINE_AA)
            cv2.circle(out, px[i], 4, (0, 0, 0), 1, cv2.LINE_AA)

    return out
