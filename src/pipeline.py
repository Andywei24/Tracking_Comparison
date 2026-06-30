from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .config import resolve_path
from .detectors import Detection, YOLO26Detector
from .reid import ReIDEmbedder
from .trackers.deep_eiou import Deep_EIoU


def detections_to_array(detections: list[Detection], min_box_area: float) -> tuple[np.ndarray, list[Detection]]:
    kept = [det for det in detections if det.width * det.height >= min_box_area]
    if not kept:
        return np.empty((0, 5), dtype=np.float32), kept
    return np.asarray([det.as_tracker_row() for det in kept], dtype=np.float32), kept


def crop_detections(frame: np.ndarray, detections: list[Detection]) -> list[np.ndarray]:
    height, width = frame.shape[:2]
    crops = []
    for det in detections:
        x1 = max(0, min(width, int(det.x1)))
        y1 = max(0, min(height, int(det.y1)))
        x2 = max(0, min(width, int(det.x2)))
        y2 = max(0, min(height, int(det.y2)))
        crops.append(frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else np.empty((0, 0, 3), dtype=frame.dtype))
    return crops


def write_mot_row(writer: csv.writer, frame_id: int, track) -> None:
    x, y, w, h = [float(value) for value in track.last_tlwh]
    writer.writerow([
        frame_id,
        int(track.track_id),
        f"{x:.2f}",
        f"{y:.2f}",
        f"{w:.2f}",
        f"{h:.2f}",
        f"{float(track.score):.4f}",
        -1,
        -1,
        -1,
    ])


def draw_tracks(frame: np.ndarray, tracks: list) -> np.ndarray:
    for track in tracks:
        x, y, w, h = [int(round(value)) for value in track.last_tlwh]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = max(0, x + w)
        y2 = max(0, y + h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
        label = f"ball #{int(track.track_id)} {float(track.score):.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    return frame


def run_pipeline(video_path: str | Path, cfg: dict[str, Any], device: str, output_root: str | Path | None = None) -> Path:
    video_path = resolve_path(video_path, Path.cwd())
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    root = resolve_path(output_root or cfg["output"]["root"])
    output_dir = root / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    mot_path = output_dir / "tracks_mot.txt"
    det_path = output_dir / "detections.csv"
    video_out_path = output_dir / "annotated.mp4"

    detector_cfg = cfg["detector"]
    reid_cfg = cfg["reid"]
    tracker_cfg = cfg["tracker"]

    detector = YOLO26Detector(
        model_path=resolve_path(detector_cfg["model_path"]),
        device=device,
        conf=detector_cfg["conf"],
        iou=detector_cfg["iou"],
        imgsz=detector_cfg["imgsz"],
        batch_size=detector_cfg["batch_size"],
        class_ids=detector_cfg.get("class_ids"),
        class_names=detector_cfg.get("class_names"),
    )
    embedder = ReIDEmbedder(
        model_name=reid_cfg["model_name"],
        model_path=resolve_path(reid_cfg["model_path"]),
        device=device,
        image_size=reid_cfg["image_size"],
        embedding_dim=reid_cfg.get("embedding_dim", 512),
    )
    tracker = Deep_EIoU(tracker_cfg, frame_rate=fps)

    writer = None
    if bool(cfg["output"].get("write_video", True)):
        fourcc = cv2.VideoWriter_fourcc(*str(cfg["output"].get("fourcc", "mp4v")))
        writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output video: {video_out_path}")

    batch_size = int(detector_cfg["batch_size"])
    progress = tqdm(total=total_frames or None, desc=f"Tracking {video_path.name}", unit="frame")
    frame_buffer: list[np.ndarray] = []
    frame_numbers: list[int] = []

    with mot_path.open("w", newline="", encoding="utf-8") as mot_file, det_path.open(
        "w", newline="", encoding="utf-8"
    ) as det_file:
        mot_writer = csv.writer(mot_file)
        det_writer = csv.writer(det_file)
        det_writer.writerow(["frame", "x1", "y1", "x2", "y2", "score", "class_id", "class_name"])

        def process_batch() -> None:
            if not frame_buffer:
                return
            batch_detections = detector.predict_batch(frame_buffer, frame_numbers)
            for frame, frame_id, detections in zip(frame_buffer, frame_numbers, batch_detections):
                for det in detections:
                    det_writer.writerow([
                        det.frame,
                        f"{det.x1:.2f}",
                        f"{det.y1:.2f}",
                        f"{det.x2:.2f}",
                        f"{det.y2:.2f}",
                        f"{det.score:.4f}",
                        det.class_id,
                        det.class_name,
                    ])

                det_array, kept_detections = detections_to_array(detections, float(tracker_cfg["MIN_BOX_AREA"]))
                crops = crop_detections(frame, kept_detections)
                embeddings = embedder.embed_crops(crops) if len(crops) else embedder.empty()
                tracks = tracker.update(det_array, embeddings)

                for track in tracks:
                    write_mot_row(mot_writer, frame_id, track)
                if writer is not None:
                    writer.write(draw_tracks(frame.copy(), tracks))
                progress.update(1)

            frame_buffer.clear()
            frame_numbers.clear()

        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            frame_buffer.append(frame)
            frame_numbers.append(frame_id)
            if len(frame_buffer) >= batch_size:
                process_batch()
        process_batch()

    progress.close()
    cap.release()
    if writer is not None:
        writer.release()

    return output_dir
