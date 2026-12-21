"""Small dependency-free IoU tracker for stable IDs between adjacent frames."""
from __future__ import annotations

def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(aa + bb - inter, 1e-9)

class IoUTracker:
    def __init__(self, threshold: float = .25, max_lost: int = 12):
        self.threshold, self.max_lost = threshold, max_lost
        self.next_id, self.tracks = 1, {}
    def update(self, boxes):
        assigned, used = {}, set()
        for idx, box in enumerate(boxes):
            best_id, best_score = None, self.threshold
            for tid, item in self.tracks.items():
                if tid in used: continue
                score = iou(box, item["box"])
                if score > best_score: best_id, best_score = tid, score
            if best_id is None:
                best_id, self.next_id = self.next_id, self.next_id + 1
            assigned[idx] = best_id
            self.tracks[best_id] = {"box": box, "lost": 0}
            used.add(best_id)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost: del self.tracks[tid]
        return [assigned[i] for i in range(len(boxes))]
