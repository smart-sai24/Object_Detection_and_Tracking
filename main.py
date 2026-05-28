import argparse
import time

import cv2

from src.detector import YOLODetector
from src.logger import TrackLogger
from src.tracker import IoUTracker
from src.video import create_video_writer, open_video_source
from src.visualizer import draw_dashboard, draw_tracks


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mini project: real-time object detection, tracking, counting, and logging."
    )
    parser.add_argument("--source", default="0", help="0 for webcam, or a video file path.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model name or path.")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument("--track-iou", type=float, default=0.35, help="IoU threshold for assigning tracking IDs.")
    parser.add_argument("--max-missed", type=int, default=20, help="Frames to keep missing tracks alive.")
    parser.add_argument("--classes", default="", help="Comma-separated class names, example: person,car,bus")
    parser.add_argument("--output", default="", help="Optional output video path, example: outputs/result.mp4")
    parser.add_argument("--csv", default="outputs/tracks.csv", help="CSV path for tracking log.")
    parser.add_argument("--line-y", type=float, default=0.55, help="Counting line position as frame-height ratio.")
    parser.add_argument("--hide-window", action="store_true", help="Process without showing the OpenCV window.")
    return parser.parse_args()


def update_crossing_count(tracks, line_y, crossing_count):
    for track in tracks:
        if track.counted or len(track.history) < 2:
            continue

        previous_y = track.history[-2][1]
        current_y = track.history[-1][1]
        crossed_down = previous_y < line_y <= current_y
        crossed_up = previous_y > line_y >= current_y

        if crossed_down or crossed_up:
            track.counted = True
            crossing_count += 1

    return crossing_count


def main():
    args = parse_args()
    class_filter = [item.strip() for item in args.classes.split(",") if item.strip()]

    detector = YOLODetector(
        model_name=args.model,
        confidence=args.confidence,
        classes=class_filter,
    )
    tracker = IoUTracker(
        iou_threshold=args.track_iou,
        max_missed_frames=args.max_missed,
    )
    logger = TrackLogger(args.csv)
    video = open_video_source(args.source)

    if not video.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    source_fps = video.get(cv2.CAP_PROP_FPS)
    if source_fps <= 1:
        source_fps = 30

    writer = None
    previous_time = time.time()
    frame_number = 0
    crossing_count = 0

    try:
        while True:
            success, frame = video.read()
            if not success:
                break

            frame_number += 1
            height, width = frame.shape[:2]
            line_y = int(height * args.line_y)

            if writer is None and args.output:
                writer = create_video_writer(args.output, source_fps, (width, height))

            detections = detector.detect(frame)
            tracks = tracker.update(detections)
            crossing_count = update_crossing_count(tracks, line_y, crossing_count)
            logger.log(frame_number, tracks)

            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            draw_tracks(frame, tracks)
            draw_dashboard(frame, fps, len(tracks), crossing_count, line_y)

            if writer:
                writer.write(frame)

            if not args.hide_window:
                cv2.imshow("Object Detection and Tracking Mini Project", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
    finally:
        video.release()
        logger.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
