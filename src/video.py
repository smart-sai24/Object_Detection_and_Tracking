from pathlib import Path

import cv2


def open_video_source(source):
    if str(source).isdigit():
        return cv2.VideoCapture(int(source))

    return cv2.VideoCapture(str(source))


def create_video_writer(output_path, fps, frame_size):
    if not output_path:
        return None

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output), fourcc, fps, frame_size)
