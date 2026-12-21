"""YOLO inference, drawing, zone evaluation, and event throttling."""
from __future__ import annotations
import time
from pathlib import Path
import cv2
from ultralytics import YOLO
from .tracking import IoUTracker

class Detector:
    def __init__(self, model_name: str = "yolo11n.pt", confidence: float = .35, device: str = ""):
        self.model = YOLO(model_name)
        self.confidence, self.device = confidence, device or None
        self.tracker = IoUTracker()
        self.last_event = {}
    def process(self, frame, zone=(.55, .12, .96, .88), event_cooldown=15):
        """Return annotated BGR frame, detections, and new zone-entry events."""
        h, w = frame.shape[:2]
        result = self.model.predict(frame, conf=self.confidence, device=self.device, verbose=False)[0]
        boxes = result.boxes
        coords = boxes.xyxy.cpu().numpy().tolist() if boxes is not None else []
        ids = self.tracker.update(coords)
        labels, events = [], []
        now = time.monotonic()
        zx1, zy1, zx2, zy2 = int(zone[0]*w), int(zone[1]*h), int(zone[2]*w), int(zone[3]*h)
        out = frame.copy()
        cv2.rectangle(out, (zx1, zy1), (zx2, zy2), (190, 105, 255), 2)
        cv2.putText(out, "RESTRICTED ZONE", (zx1, max(22, zy1-8)), cv2.FONT_HERSHEY_SIMPLEX, .55, (210,160,255), 2)
        for i, (xyxy, track_id) in enumerate(zip(coords, ids)):
            x1,y1,x2,y2 = map(int, xyxy)
            cls = int(boxes.cls[i].item())
            label = str(result.names.get(cls, cls))
            conf = float(boxes.conf[i].item())
            inside = x1 < zx2 and x2 > zx1 and y1 < zy2 and y2 > zy1
            labels.append({"label": label, "confidence": conf, "track_id": track_id, "in_zone": inside})
            color = (80, 220, 170) if inside else (210, 170, 255)
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            cv2.putText(out, f"{label} #{track_id} {conf:.0%}", (x1, max(18,y1-7)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
            if inside and label == "person" and now-self.last_event.get(track_id, -1e9) >= event_cooldown:
                events.append({"label": label, "confidence": conf, "track_id": track_id})
                self.last_event[track_id] = now
        return out, labels, events

def available_model(path: str) -> str:
    p = Path(path)
    if p.exists() and not p.is_file(): raise ValueError("Model path must be a file")
    return str(p) if p.is_file() else path
