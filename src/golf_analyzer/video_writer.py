from pathlib import Path
import cv2
import numpy as np

# Codec preference order: H.264 → mp4v → XVID (with .avi extension)
_CODECS = [
    ("avc1", ".mp4"),
    ("mp4v", ".mp4"),
    ("XVID", ".avi"),
]


def _choose_writer(path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    for fourcc_str, ext in _CODECS:
        out_path = path.with_suffix(ext)
        fourcc = cv2.VideoWriter.fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, out_path
        writer.release()
    raise RuntimeError("No suitable video codec found (tried avc1, mp4v, XVID).")


class VideoWriter:
    """Context manager that writes annotated frames to a video file."""

    def __init__(self, path: Path, fps: float, width: int, height: int) -> None:
        self._path = path
        self._fps = fps
        self._width = width
        self._height = height
        self._writer: cv2.VideoWriter | None = None
        self.output_path: Path | None = None

    def __enter__(self) -> "VideoWriter":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._writer, self.output_path = _choose_writer(
            self._path, self._fps, self._width, self._height
        )
        return self

    def __exit__(self, *_) -> None:
        if self._writer is not None:
            self._writer.release()

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("VideoWriter must be used as a context manager.")
        self._writer.write(frame)
