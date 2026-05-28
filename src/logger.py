import csv
from pathlib import Path


class TrackLogger:
    def __init__(self, csv_path=None):
        self.csv_path = Path(csv_path) if csv_path else None
        self.file = None
        self.writer = None

        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.csv_path.open("w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.file)
            self.writer.writerow(
                [
                    "frame",
                    "track_id",
                    "label",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "center_x",
                    "center_y",
                ]
            )

    def log(self, frame_number, tracks):
        if not self.writer:
            return

        for track in tracks:
            x1, y1, x2, y2 = track.box
            center_x, center_y = track.history[-1] if track.history else (0, 0)
            self.writer.writerow(
                [
                    frame_number,
                    track.track_id,
                    track.label,
                    round(track.confidence, 4),
                    x1,
                    y1,
                    x2,
                    y2,
                    center_x,
                    center_y,
                ]
            )

    def close(self):
        if self.file:
            self.file.close()
