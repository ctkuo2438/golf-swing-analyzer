from __future__ import annotations

import logging
import sys
from pathlib import Path

from golf_analyzer.cli import parse_args
from golf_analyzer.exporter import export_csv, export_json
from golf_analyzer.overlay import draw_skeleton
from golf_analyzer.pose_estimator import PoseEstimator
from golf_analyzer.video_reader import VideoReader
from golf_analyzer.video_writer import VideoWriter

logging.basicConfig(
    level=logging.INFO, # print INFO, WARNING, ERROR, CRITICAL
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path: Path = args.input_path.resolve() # resolve to absolute path for clearer logging

    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1

    # default output directory is ./output, create it if it doesn't exist
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem # filename without suffix, e.g. "swing" from "swing.mp4"
    json_path = args.output_dir / f"{stem}_landmarks.json"
    csv_path = args.output_dir / f"{stem}_landmarks.csv"
    video_out_path = args.output_dir / f"{stem}_annotated.mp4"

    results = [] # record each fps's landmarks for export, even if no pose is detected (landmarks=None)
    detected = 0
    with VideoReader(input_path) as reader:
        fps = reader.fps
        width = reader.width
        height = reader.height
        total = reader.frame_count

        logger.info(
            "Input: %s  |  %dx%d  |  %.2f fps  |  ~%d frames",
            input_path.name, width, height, fps, total,
        )

        # Only initialize VideoWriter if we're actually going to write a video (i.e. --no-video not set).
        if not args.no_video:
            writer_ctx = VideoWriter(video_out_path, fps, width, height)
        else:
            writer_ctx = _NullWriter()

        with PoseEstimator(
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as estimator:
            with writer_ctx as writer:
                for frame_index, timestamp_ms, frame in reader.frames():
                    result = estimator.estimate(frame_index, timestamp_ms, frame)
                    results.append(result)

                    if result.landmarks is not None:
                        detected += 1
                        annotated = draw_skeleton(frame, result.landmarks, width, height)
                    else:
                        annotated = frame

                    writer.write(annotated)
                    # Log progress every 30 frames to avoid spamming the console, but still give feedback on long videos.
                    if frame_index % 30 == 0:
                        logger.info("  processed frame %d / %d", frame_index, total)

    logger.info("Pose detected in %d / %d frames.", detected, len(results))

    export_json(results, json_path, fps)
    logger.info("JSON exported: %s", json_path)

    export_csv(results, csv_path)
    logger.info("CSV  exported: %s", csv_path)

    if not args.no_video and hasattr(writer_ctx, "output_path"):
        logger.info("Video exported: %s", writer_ctx.output_path)

    if args.analyze:
        from golf_analyzer.kinematics import analyze
        from golf_analyzer.kinematic_plots import plot_summary

        logger.info("Running kinematic analysis...")
        report = analyze(csv_path, fps=fps, address_frame=args.address_frame)
        plot_summary(report, args.output_dir)
        logger.info("Kinematic plots saved to: %s", args.output_dir)
        if report.tempo is not None:
            logger.info(
                "Swing tempo: %.2f:1 (backswing %d frames / downswing %d frames)",
                report.tempo.tempo_ratio,
                report.tempo.backswing_frames,
                report.tempo.downswing_frames,
            )

    return 0


class _NullWriter:
    """
    No-op replacement for VideoWriter when --no-video is set.
    """
    output_path = None

    def __enter__(self):
        return self
    
    def __exit__(self, *_):
        pass
    
    def write(self, frame):
        pass


if __name__ == "__main__":
    sys.exit(main())
