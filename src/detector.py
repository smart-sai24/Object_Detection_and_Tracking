from dataclasses import dataclass

from ultralytics import YOLO


@dataclass
class Detection:
    box: tuple
    label: str
    confidence: float


class YOLODetector:
    def __init__(self, model_name="yolov8n.pt", confidence=0.35, classes=None):
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.classes = {item.strip().lower() for item in classes or [] if item.strip()}

    def detect(self, frame):
        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = results.names[class_id]

            if self.classes and label.lower() not in self.classes:
                continue

            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    label=label,
                    confidence=confidence,
                )
            )

        return detections
