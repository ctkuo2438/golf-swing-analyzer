import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from golf_analyzer.pose_estimator import FrameResult, LANDMARK_NAMES


def export_json(results: List[FrameResult], output_path: Path, fps: float) -> None:
    """
    Export pose results to a JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames_data = []
    for fr in results:
        if fr.landmarks is None:
            lm_data = None
        else:
            lm_data = [
                {
                    "name": lm.name,
                    "x": round(lm.x, 6),
                    "y": round(lm.y, 6),
                    "z": round(lm.z, 6),
                    "visibility": round(lm.visibility, 6),
                }
                for lm in fr.landmarks
            ]
        frames_data.append(
            {
                "frame_index": fr.frame_index,
                "timestamp_ms": round(fr.timestamp_ms, 3),
                "landmarks": lm_data,
            }
        )

    payload = {
        "metadata": {
            "total_frames": len(results),
            "fps": fps,
            "landmark_count": 33,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        },
        "frames": frames_data,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def export_csv(results: List[FrameResult], output_path: Path) -> None:
    """
    Export pose results to a CSV file (one row per frame, 134 columns).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build header: frame_index, timestamp_ms, then {name}_{axis} for all 33 landmarks
    header = ["frame_index", "timestamp_ms"]
    for name in LANDMARK_NAMES:
        header += [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_visibility"]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for fr in results:
            row = [fr.frame_index, round(fr.timestamp_ms, 3)]
            if fr.landmarks is None:
                row += [""] * (33 * 4)
            else:
                for lm in fr.landmarks:
                    row += [
                        round(lm.x, 6),
                        round(lm.y, 6),
                        round(lm.z, 6),
                        round(lm.visibility, 6),
                    ]
            writer.writerow(row)
