# Task 4: Object Detection and Tracking Mini Project

This mini project detects objects in a live webcam feed or video file, assigns tracking IDs, draws object paths, counts line crossings, and saves tracking results for later analysis.

## Project Objective

Build a real-time computer vision system that can:

- Capture video using OpenCV
- Detect objects using a pre-trained YOLO model
- Track detected objects across frames
- Display bounding boxes, class labels, confidence scores, and tracking IDs
- Count objects crossing a virtual line
- Save processed output video and CSV tracking logs

## Project Structure

```text
task_3/
  main.py                      Main application entry point
  object_detector_tracker.py   Compatibility runner
  requirements.txt             Python dependencies
  README.md                    Project documentation
  outputs/                     Saved videos and CSV logs
  src/
    detector.py                YOLO detection module
    tracker.py                 IoU tracking module
    visualizer.py              Drawing and dashboard module
    logger.py                  CSV tracking logger
    video.py                   Video input/output helpers
```

## Technologies Used

- Python
- OpenCV
- YOLOv8 from Ultralytics
- IoU-based object tracking
- CSV logging

## Setup

```bash
cd task_3
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The first run may download the YOLO model file automatically.

## Run with Webcam

```bash
python main.py --source 0
```

## Run with a Video File

```bash
python main.py --source path\to\video.mp4
```

## Save Output Video and Tracking Log

```bash
python main.py --source 0 --output outputs/result.mp4 --csv outputs/tracks.csv
```

## Detect Only Selected Classes

```bash
python main.py --source 0 --classes person,car,bus
```

## Run Without Display Window

Useful when processing a file in the background:

```bash
python main.py --source path\to\video.mp4 --hide-window --output outputs/result.mp4
```

## Command Options

| Option | Description | Default |
| --- | --- | --- |
| `--source` | Webcam index or video file path | `0` |
| `--model` | YOLO model name or file path | `yolov8n.pt` |
| `--confidence` | Minimum detection confidence | `0.35` |
| `--track-iou` | IoU threshold for assigning tracking IDs | `0.35` |
| `--max-missed` | Frames to keep a missing object alive | `20` |
| `--classes` | Comma-separated class filter | all classes |
| `--output` | Optional processed video output path | none |
| `--csv` | CSV tracking log path | `outputs/tracks.csv` |
| `--line-y` | Counting line position as frame-height ratio | `0.55` |
| `--hide-window` | Runs without showing video window | off |

## Controls

- Press `q` to quit
- Press `Esc` to quit

## Output

The app can generate:

- A real-time OpenCV display window
- Bounding boxes with labels and confidence scores
- Unique tracking IDs
- Motion trails for tracked objects
- A virtual counting line
- Line-crossing count
- Processed video file, for example `outputs/result.mp4`
- CSV tracking log, for example `outputs/tracks.csv`

CSV columns:

```text
frame, track_id, label, confidence, x1, y1, x2, y2, center_x, center_y
```

## How It Works

1. OpenCV reads frames from the webcam or video file.
2. YOLO detects objects in each frame.
3. Each detection stores a class label, confidence score, and bounding box.
4. The tracker compares new detections with previous tracks using IoU.
5. If a detection matches an existing object, it keeps the same ID.
6. If it does not match, a new tracking ID is created.
7. The visualizer draws boxes, labels, IDs, object paths, and dashboard metrics.
8. The logger writes tracking information to CSV.
9. Optional video writer saves the processed result.

## Notes

This project uses a lightweight IoU tracker so the tracking logic is easy to understand and suitable for a mini project submission. For more advanced production tracking, it can be extended with SORT, ByteTrack, or Deep SORT.
