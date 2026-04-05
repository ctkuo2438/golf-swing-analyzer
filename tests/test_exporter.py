import csv
import json
from pathlib import Path

import pytest

from golf_analyzer.exporter import export_csv, export_json
from golf_analyzer.pose_estimator import LANDMARK_NAMES


def test_json_structure(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.json"
    export_json(sample_frame_results, out, fps=30.0)

    assert out.exists()
    data = json.loads(out.read_text())

    assert data["metadata"]["total_frames"] == 3
    assert data["metadata"]["fps"] == 30.0
    assert data["metadata"]["landmark_count"] == 33
    assert "exported_at" in data["metadata"]
    assert len(data["frames"]) == 3


def test_json_landmarks_present(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.json"
    export_json(sample_frame_results, out, fps=30.0)
    data = json.loads(out.read_text())

    frame0 = data["frames"][0]
    assert frame0["frame_index"] == 0
    assert len(frame0["landmarks"]) == 33
    lm = frame0["landmarks"][0]
    assert set(lm.keys()) == {"name", "x", "y", "z", "visibility"}


def test_json_none_landmarks(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.json"
    export_json(sample_frame_results, out, fps=30.0)
    data = json.loads(out.read_text())

    # frame_index=1 has no pose
    frame1 = data["frames"][1]
    assert frame1["landmarks"] is None


def test_csv_column_count(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.csv"
    export_csv(sample_frame_results, out)

    with out.open() as f:
        reader = csv.reader(f)
        header = next(reader)

    expected = 2 + 33 * 4  # frame_index, timestamp_ms + 33 landmarks × 4 fields
    assert len(header) == expected


def test_csv_row_count(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.csv"
    export_csv(sample_frame_results, out)

    with out.open() as f:
        rows = list(csv.reader(f))

    assert len(rows) == 1 + 3  # header + 3 frames


def test_csv_empty_on_no_pose(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.csv"
    export_csv(sample_frame_results, out)

    with out.open() as f:
        rows = list(csv.reader(f))

    # frame_index=1 (row index 2 in file = rows[2]) should have empty landmark fields
    no_pose_row = rows[2]
    assert no_pose_row[0] == "1"  # frame_index
    assert all(v == "" for v in no_pose_row[2:])


def test_csv_header_names(tmp_path, sample_frame_results):
    out = tmp_path / "landmarks.csv"
    export_csv(sample_frame_results, out)

    with out.open() as f:
        header = next(csv.reader(f))

    assert header[0] == "frame_index"
    assert header[1] == "timestamp_ms"
    assert header[2] == f"{LANDMARK_NAMES[0]}_x"
    assert header[3] == f"{LANDMARK_NAMES[0]}_y"
    assert header[4] == f"{LANDMARK_NAMES[0]}_z"
    assert header[5] == f"{LANDMARK_NAMES[0]}_visibility"
