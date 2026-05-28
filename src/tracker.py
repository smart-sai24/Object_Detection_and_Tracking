import time
from dataclasses import dataclass, field


def calculate_iou(first_box, second_box):
    first_x1, first_y1, first_x2, first_y2 = first_box
    second_x1, second_y1, second_x2, second_y2 = second_box

    intersection_x1 = max(first_x1, second_x1)
    intersection_y1 = max(first_y1, second_y1)
    intersection_x2 = min(first_x2, second_x2)
    intersection_y2 = min(first_y2, second_y2)

    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    first_area = max(0, first_x2 - first_x1) * max(0, first_y2 - first_y1)
    second_area = max(0, second_x2 - second_x1) * max(0, second_y2 - second_y1)
    union_area = first_area + second_area - intersection_area

    if union_area == 0:
        return 0.0

    return intersection_area / union_area


def center_of(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2


@dataclass
class Track:
    track_id: int
    box: tuple
    label: str
    confidence: float
    missed_frames: int = 0
    last_seen: float = field(default_factory=time.time)
    history: list = field(default_factory=list)
    counted: bool = False

    def update(self, detection):
        self.box = detection.box
        self.label = detection.label
        self.confidence = detection.confidence
        self.missed_frames = 0
        self.last_seen = time.time()
        self.history.append(center_of(self.box))
        self.history = self.history[-30:]


class IoUTracker:
    def __init__(self, iou_threshold=0.35, max_missed_frames=20):
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.next_track_id = 1
        self.tracks = []

    def update(self, detections):
        matched_track_ids = set()
        matched_detection_ids = set()

        possible_matches = []
        for track_index, track in enumerate(self.tracks):
            for detection_index, detection in enumerate(detections):
                if track.label != detection.label:
                    continue

                iou = calculate_iou(track.box, detection.box)
                if iou >= self.iou_threshold:
                    possible_matches.append((iou, track_index, detection_index))

        possible_matches.sort(reverse=True, key=lambda item: item[0])

        for _, track_index, detection_index in possible_matches:
            track = self.tracks[track_index]
            if track.track_id in matched_track_ids or detection_index in matched_detection_ids:
                continue

            track.update(detections[detection_index])
            matched_track_ids.add(track.track_id)
            matched_detection_ids.add(detection_index)

        for track in self.tracks:
            if track.track_id not in matched_track_ids:
                track.missed_frames += 1

        self.tracks = [
            track
            for track in self.tracks
            if track.missed_frames <= self.max_missed_frames
        ]

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detection_ids:
                continue

            track = Track(
                track_id=self.next_track_id,
                box=detection.box,
                label=detection.label,
                confidence=detection.confidence,
            )
            track.history.append(center_of(track.box))
            self.tracks.append(track)
            self.next_track_id += 1

        return self.tracks
