from pathlib import Path
from typing import Iterator, Tuple
import cv2
import numpy as np

class VideoReader:
    """
    OpenCV's VideoCapture does not support context management, 
    so we manage it manually.
    
    Context manager that iterates over video frames.

    Yields (frame_index, timestamp_ms, frame_bgr) tuples.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._cap: cv2.VideoCapture | None = None

    # when use with VideoReader(...) as reader, python will call __enter__ and __exit__ automatically
    def __enter__(self) -> "VideoReader":
        if not self._path.exists():
            raise FileNotFoundError(f"Video file not found: {self._path}")
        # Open the video file
        self._cap = cv2.VideoCapture(str(self._path))
        # Check if the video was opened successfully
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video file: {self._path}")
        # return VideoReader instance to the variable after "as" in the with statement
        return self

    # when the with block is exited, python will call __exit__ automatically, 
    #   we release the video capture resource here
    # *_ : exc_type, exc_value, traceback, we ignore them because we don't need to handle exceptions here
    def __exit__(self, *_) -> None:
        if self._cap is not None:
            self._cap.release()

    # properties to get video metadata
    # use property decoratoor to make these methods look like attributes when accessed
    # ex: reader.fps instead fo reader.fps()
    @property
    def fps(self) -> float:
        # we require the video to be open to get the fps, so we call _require_open() to ensure that
        cap = self._require_open()
        # OpenCV returns fps as a float, but it can be 0 if the video does not provide this information.
        return cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        cap = self._require_open()
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def width(self) -> int:
        cap = self._require_open()
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        cap = self._require_open()
        return int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # frames() is a generator that yields (index, timestamp_ms, frame) tuples for each frame in the video
    # the purpose of this method is to allow users to iterate over video frames in a memory-efficient way, 
    #   without loading the entire video into memory at once
    def frames(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        cap = self._require_open()
        index = 0
        while True:
            # read this current frame, 
            #   ret is a boolean indicating if the frame was read successfully, 
            #   frame is the actual image data
            ret, frame = cap.read()
            if not ret:
                break
            # get the timestamp of the current frame in milliseconds
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            # yield the index, timestamp, and frame data to the caller
            yield index, timestamp_ms, frame
            index += 1 # increment the frame index for the next iteration
    
    def _require_open(self) -> cv2.VideoCapture:
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("VideoReader must be used as a context manager.")
        return self._cap