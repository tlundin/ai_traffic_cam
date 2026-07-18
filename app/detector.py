"""YOLO vehicle detection + tracking and frame annotation."""

import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

BOX_COLOR = (80, 200, 60)
TEXT_COLOR = (255, 255, 255)
FULL_W, FULL_H = 2560, 1920
MARK_COLORS = [
    (0, 165, 255),   # orange
    (0, 220, 120),   # green
    (255, 180, 0),   # cyan-ish
    (200, 80, 255),  # pink
]


class VehicleDetector:
    def __init__(self, model_path: str, classes: list[int], confidence: float, imgsz: int,
                 speed_estimator=None, guide_lines=None, marks_path: str | None = None):
        self._model = YOLO(model_path)
        self._classes = classes
        self._conf = confidence
        self._imgsz = imgsz
        self._names = self._model.names
        self._speed = speed_estimator
        self._guide_lines = guide_lines or []
        self._marks_path = Path(marks_path) if marks_path else None
        self._marks: list[dict] = []
        self._marks_mtime = None
        self._marks_check_t = 0.0
        self._reload_marks(force=True)

    def _reload_marks(self, force: bool = False) -> None:
        if self._marks_path is None:
            return
        now = time.monotonic()
        if not force and now - self._marks_check_t < 0.5:
            return
        self._marks_check_t = now
        if not self._marks_path.exists():
            self._marks = []
            self._marks_mtime = None
            return
        mtime = self._marks_path.stat().st_mtime
        if not force and mtime == self._marks_mtime:
            return
        try:
            data = json.loads(self._marks_path.read_text(encoding="utf-8"))
            pts = data.get("points") or []
            self._marks = [
                {"label": p.get("label") or f"P{i+1}", "x": float(p["x"]), "y": float(p["y"])}
                for i, p in enumerate(pts)
                if "x" in p and "y" in p
            ]
            self._marks_mtime = mtime
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    def _draw_guide_lines(self, frame) -> None:
        """Draw configurable overlays (coords are full-res 2560x1920)."""
        if not self._guide_lines:
            return
        frame_h, frame_w = frame.shape[:2]
        sx = frame_w / FULL_W
        sy = frame_h / FULL_H
        for line in self._guide_lines:
            p1 = line["p1"]
            p2 = line["p2"]
            a = (int(p1[0] * sx), int(p1[1] * sy))
            b = (int(p2[0] * sx), int(p2[1] * sy))
            color = tuple(int(c) for c in line.get("color", (0, 220, 255)))
            thickness = int(line.get("thickness", 3))
            cv2.line(frame, a, b, color, thickness, cv2.LINE_AA)
            label = line.get("label")
            if label:
                mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2 - 8)
                cv2.putText(
                    frame, label, mid, cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2, cv2.LINE_AA,
                )

    def _draw_marks(self, frame) -> None:
        """Draw operator calibration dots (coords are full-res 2560x1920)."""
        self._reload_marks()
        if not self._marks:
            return
        frame_h, frame_w = frame.shape[:2]
        sx = frame_w / FULL_W
        sy = frame_h / FULL_H
        pts = []
        for i, m in enumerate(self._marks):
            x = int(round(m["x"] * sx))
            y = int(round(m["y"] * sy))
            pts.append((x, y))
            color = MARK_COLORS[i % len(MARK_COLORS)]
            cv2.circle(frame, (x, y), 10, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 12, (255, 255, 255), 2, cv2.LINE_AA)
            label = m.get("label") or f"P{i+1}"
            cv2.putText(
                frame, label, (x + 14, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA,
            )
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], (255, 255, 255), 2, cv2.LINE_AA)

    def process(self, frame):
        """Run tracking on a frame; returns (annotated_frame, tracks).

        tracks is a list of dicts (one per tracked vehicle) with id, class,
        box and, when available, road-plane position and speed.
        """
        result = self._model.track(
            frame,
            persist=True,
            classes=self._classes,
            conf=self._conf,
            imgsz=self._imgsz,
            verbose=False,
        )[0]

        frame_h, frame_w = frame.shape[:2]
        # Do not paint P1–P4 / guide overlays on the live feed: they sit on
        # vehicles and pollute plate crops / thumbnails. Speed still uses
        # operator_marks.json via SpeedEstimator (independent of drawing).
        boxes = result.boxes
        tracks = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                cls_name = self._names[int(box.cls[0])]
                track_id = int(box.id[0]) if box.id is not None else None

                label = f"{cls_name}"
                if track_id is not None:
                    label += f" #{track_id}"

                px_u = (x1 + x2) / 2.0
                px_v = float(y2)
                box_h = float(y2 - y1)
                obs = None
                if self._speed is not None and track_id is not None:
                    obs = self._speed.update(
                        track_id, px_u, px_v, frame_w, frame_h,
                        box_h=box_h, cls=cls_name,
                    )
                    if obs["mph"] is not None:
                        label += f" {obs['mph']:.0f} mph"
                    if obs["in_zone"]:
                        label += f" @{obs['pos']:.2f}"
                tracks.append({
                    "id": track_id,
                    "cls": cls_name,
                    "box": (x1, y1, x2, y2),
                    "px": (px_u, px_v),
                    "frame_size": (frame_w, frame_h),
                    "obs": obs,
                })

                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 3)
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv2.rectangle(frame, (x1, y1 - th - baseline - 6), (x1 + tw + 6, y1), BOX_COLOR, -1)
                cv2.putText(
                    frame, label, (x1 + 3, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_COLOR, 2, cv2.LINE_AA,
                )
        return frame, tracks
