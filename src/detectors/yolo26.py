from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Detection:
    frame: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_tracker_row(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2, self.score]


def class_name_allowed(class_name: str, allowed_names: Iterable[str] | None) -> bool:
    if not allowed_names:
        return True
    normalized = str(class_name).strip().lower()
    return normalized in {str(name).strip().lower() for name in allowed_names}


class YOLO26Detector:
    def __init__(
        self,
        model_path: str | Path,
        device: str,
        conf: float,
        iou: float,
        imgsz: str | int | list[int] | tuple[int, ...] | None,
        batch_size: int,
        class_ids: Iterable[int] | None,
        class_names: Iterable[str] | None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing dependency `ultralytics`. Install requirements.txt before running YOLO26."
            ) from exc

        self.model = YOLO(str(model_path))
        self.device = device
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = self._normalize_imgsz(imgsz)
        self.batch_size = max(1, int(batch_size))
        self.class_ids = self._normalize_class_ids(class_ids)
        self.class_names = [str(name).strip().lower() for name in (class_names or []) if str(name).strip()]

    @staticmethod
    def _normalize_class_ids(class_ids: Iterable[int] | None) -> list[int] | None:
        if class_ids is None:
            return None
        ids = [int(value) for value in class_ids]
        return ids or None

    @staticmethod
    def _normalize_imgsz(imgsz: str | int | list[int] | tuple[int, ...] | None):
        if imgsz in (None, "", "none", "None"):
            return None
        if isinstance(imgsz, str):
            value = imgsz.strip().lower()
            if value in {"native", "original", "source"}:
                return "native"
            parts = [part.strip() for part in value.replace("(", "").replace(")", "").split(",") if part.strip()]
            return [int(part) for part in parts] if len(parts) > 1 else int(parts[0])
        if isinstance(imgsz, (list, tuple)):
            return [int(value) for value in imgsz]
        return int(imgsz)

    def _predict_imgsz(self, frames: list[np.ndarray]):
        if self.imgsz != "native":
            return self.imgsz
        shapes = {frame.shape[:2] for frame in frames}
        if len(shapes) != 1:
            raise ValueError("detector.imgsz='native' requires frames in a batch to have the same size.")
        height, width = next(iter(shapes))
        return [int(height), int(width)]

    def _class_name(self, class_id: int) -> str:
        names = getattr(self.model, "names", {})
        if isinstance(names, dict):
            return str(names.get(int(class_id), "")).lower()
        if isinstance(names, (list, tuple)) and 0 <= int(class_id) < len(names):
            return str(names[int(class_id)]).lower()
        return ""

    def predict_batch(self, frames: list[np.ndarray], frame_numbers: list[int]) -> list[list[Detection]]:
        results = self.model.predict(
            source=list(frames),
            conf=self.conf,
            iou=self.iou,
            imgsz=self._predict_imgsz(frames),
            device=self.device,
            classes=self.class_ids,
            batch=self.batch_size,
            verbose=False,
        )

        batch_detections: list[list[Detection]] = []
        for frame_number, result in zip(frame_numbers, results):
            boxes = getattr(result, "boxes", None)
            detections: list[Detection] = []
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                scores = boxes.conf.detach().cpu().numpy()
                class_ids = boxes.cls.detach().cpu().numpy().astype(int)
                for box, score, class_id in zip(xyxy, scores, class_ids):
                    class_name = self._class_name(int(class_id))
                    if self.class_ids is None and not class_name_allowed(class_name, self.class_names):
                        continue
                    x1, y1, x2, y2 = [float(value) for value in box]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    detections.append(
                        Detection(
                            frame=frame_number,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            score=float(score),
                            class_id=int(class_id),
                            class_name=class_name,
                        )
                    )
            batch_detections.append(detections)
        return batch_detections
