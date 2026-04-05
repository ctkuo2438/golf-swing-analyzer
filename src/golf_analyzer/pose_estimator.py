'''
3D Pose Estimation, using MediaPipe PoseLandmarker (Tasks API) for per-frame extraction.
'''
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import mediapipe as mp
import numpy as np

from golf_analyzer.model import get_model_path

logger = logging.getLogger(__name__)
# logging.getLogger("golf_analyzer.pose_estimator").setLevel(logging.DEBUG)

_vision = mp.tasks.vision

# BlazePose 33 landmark names in index order
LANDMARK_NAMES: List[str] = [lm.name for lm in _vision.PoseLandmark]

# Connections as (start_index, end_index) pairs
POSE_CONNECTIONS: List[tuple[int, int]] = [
    (c.start, c.end)
    for c in _vision.PoseLandmarksConnections.POSE_LANDMARKS
]

# frozen=True makes the dataclass immutable, 
#   meaning that once an instance is created, its fields cannot be modified.
@dataclass(frozen=True)
class Landmark:
    name: str
    x: float # normalized [0, 1] horizontal (image coords)
    y: float # normalized [0, 1] vertical (image coords)
    z: float # metric depth relative to hips (world coords)
    visibility: float # [0, 1]


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    timestamp_ms: float
    landmarks: Optional[List[Landmark]] # None if no pose detected


class PoseEstimator:
    """
    Wraps MediaPipe PoseLandmarker (Tasks API) for per-frame extraction.

    output 33 landmarks with x, y in normalized image coordinates, 
    z in metric world coordinates relative to hips, and visibility score.
    """

    def __init__(self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Path | None = None,
        ) -> None:

        resolved_model = get_model_path(model_path)

        options = _vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=_vision.RunningMode.VIDEO,
            num_poses=1, # only care about the most prominent pose in the video (the golfer)
            min_pose_detection_confidence=min_detection_confidence, # human
            min_pose_presence_confidence=min_detection_confidence, # 33 landmarks
            min_tracking_confidence=min_tracking_confidence, # tracking the detected pose across frames
        )
        # we create the PoseLandmarker instance from the options, this will load the model and prepare it for inference
        self._landmarker = _vision.PoseLandmarker.create_from_options(options)

    def estimate(self, frame_index: int, timestamp_ms: float, frame_bgr: np.ndarray) -> FrameResult:
        # Google MediaPipe input format should be in RGB order, but OpenCV reads images in BGR order
        frame_rgb = frame_bgr[:, :, ::-1].copy()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # detect pose landmarks for this frame, we pass the timestamp in milliseconds to the detect_for_video method,
        #   this allows MediaPipe to use temporal information across frames to improve detection and tracking performance
        # result will contain pose_landmarks and pose_world_landmarks, both are lists of normalized landmarks
        result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))

        # if no pose is detected
        if not result.pose_landmarks:
            logger.warning("No pose detected in frame %d (%.1f ms)", frame_index, timestamp_ms)
            return FrameResult(frame_index=frame_index, timestamp_ms=timestamp_ms, landmarks=None)

        nl = result.pose_landmarks[0] # normalized image landmarks
        wl = result.pose_world_landmarks[0] if result.pose_world_landmarks else nl

        landmarks = [
            Landmark(
                name=LANDMARK_NAMES[i],
                x=float(nl[i].x),
                y=float(nl[i].y),
                z=float(wl[i].z),
                visibility=float(nl[i].visibility),
            )
            for i in range(len(LANDMARK_NAMES))
        ]

        return FrameResult(frame_index=frame_index, timestamp_ms=timestamp_ms, landmarks=landmarks)

    def close(self) -> None:
        self._landmarker.close()

    # when use with PoseEstimator(...) as estimator, python will call __enter__ and __exit__ automatically
    # __enter__ should return the PoseEstimator instance to the variable after "as" in the with statement,
    def __enter__(self) -> PoseEstimator:
        return self
    # __exit__ is called when the with block is exited, we call close() to release resources
    def __exit__(self, *_) -> None:
        self.close()
