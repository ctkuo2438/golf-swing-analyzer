"""
Download the MediaPipe PoseLandmarker model if not already cached.
"""

import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
_DEFAULT_MODEL_DIR = Path(__file__).parent.parent.parent / "models"
_MODEL_FILENAME = "pose_landmarker_full.task"


def get_model_path(model_dir: Path | None = None) -> Path:
    """Return path to the model file, downloading it if necessary."""
    directory = model_dir or _DEFAULT_MODEL_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _MODEL_FILENAME

    if not path.exists():
        logger.info("Downloading PoseLandmarker model to %s ...", path)
        urllib.request.urlretrieve(_MODEL_URL, path)
        logger.info("Download complete.")

    return path
