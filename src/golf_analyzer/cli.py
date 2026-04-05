import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="golf-analyzer",
        description="Analyze a golf swing MP4: extract pose landmarks and overlay skeleton.",
    )

    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the input MP4 video file.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"), # default output directory is ./output
        help="Directory for output files (default: ./output).",
    )

    # how confident the model must be to consider a pose detected in a frame (0 to 1)
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        metavar="CONF",
        help="Minimum pose detection confidence (default: 0.5).",
    )

    # Tracking confidence = how sure MediaPipe is that the person
    # in the current frame is the same person from the previous frame.
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        metavar="CONF",
        help="Minimum pose tracking confidence (default: 0.5).",
    )

    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing the annotated output video.",
    )

    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run kinematic analysis after export and generate matplotlib plots.",
    )

    parser.add_argument(
        "--address-frame",
        type=int,
        default=0,
        metavar="N",
        help="Frame index of the address position for head stability (default: 0).",
    )

    return parser.parse_args(argv)

# python -m golf_analyzer swing.mp4
# python -m golf_analyzer swing.mp4 --output-dir results/
# python -m golf_analyzer swing.mp4 --min-detection-confidence 0.7 --no-video