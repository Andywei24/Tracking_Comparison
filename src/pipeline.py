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
from .sam3_fallback import (
    Sam3FallbackRunner,
    TrackRow,
    draw_fused_tracks_video,
    find_hard_window_result,
    fuse_tracks,
    track_to_row,
    write_fusion_report,
    write_mot_rows,
    write_sam3_csv,
    write_track_row,
)
from .trackers.deep_eiou import Deep_EIoU


def compute_sampling(input_fps: float, total_source_frames: int, target_fps: float | None) -> tuple[int, float, int]:
    if target_fps is None or target_fps <= 0 or target_fps >= input_fps:
        return 1, input_fps, total_source_frames
    source_frame_stride = max(1, int(round(input_fps / target_fps)))
    output_fps = input_fps / source_frame_stride
    total_output_frames = (total_source_frames + source_frame_stride - 1) // source_frame_stride
    return source_frame_stride, output_fps, total_output_frames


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
    write_track_row(writer, track_to_row(frame_id, track))


def load_detections_csv(path: Path) -> dict[int, list[Detection]]:
    if not path.is_file():
        raise FileNotFoundError(f"Baseline detections not found: {path}")
    detections_by_frame: dict[int, list[Detection]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame = int(row["frame"])
            detections_by_frame.setdefault(frame, []).append(
                Detection(
                    frame=frame,
                    x1=float(row["x1"]),
                    y1=float(row["y1"]),
                    x2=float(row["x2"]),
                    y2=float(row["y2"]),
                    score=float(row["score"]),
                    class_id=int(row["class_id"]),
                    class_name=row["class_name"],
                )
            )
    return detections_by_frame


def load_mot_tracks(path: Path) -> dict[int, list[TrackRow]]:
    if not path.is_file():
        raise FileNotFoundError(f"Baseline MOT tracks not found: {path}")
    tracks_by_frame: dict[int, list[Any]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 7:
                continue
            frame = int(row[0])
            tracks_by_frame.setdefault(frame, []).append(
                TrackRow(
                    frame=frame,
                    track_id=int(row[1]),
                    x=float(row[2]),
                    y=float(row[3]),
                    w=float(row[4]),
                    h=float(row[5]),
                    score=float(row[6]),
                )
            )
    return tracks_by_frame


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


def run_pipeline(
    video_path: str | Path,
    cfg: dict[str, Any],
    device: str,
    output_root: str | Path | None = None,
    refine_only: bool = False,
) -> Path:
    video_path = resolve_path(video_path, Path.cwd())
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    input_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_fps_cfg = cfg["output"].get("target_fps")
    target_fps = float(target_fps_cfg) if target_fps_cfg not in (None, "", 0) else None
    source_frame_stride, output_fps, total_frames = compute_sampling(input_fps, total_source_frames, target_fps)

    root = resolve_path(output_root or cfg["output"]["root"])
    output_dir = root / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    mot_path = output_dir / "tracks_mot.txt"
    det_path = output_dir / "detections.csv"
    video_out_path = output_dir / "annotated.mp4"
    sam3_path = output_dir / "sam3_tracks.csv"
    fused_mot_path = output_dir / "tracks_fused_mot.txt"
    fusion_report_path = output_dir / "fusion_report.json"
    fused_video_out_path = output_dir / "annotated_fused.mp4"

    detector_cfg = cfg["detector"]
    reid_cfg = cfg["reid"]
    tracker_cfg = cfg["tracker"]
    sam3_cfg = cfg.get("sam3", {})
    use_reid = bool(tracker_cfg.get("WITH_REID", False))

    detections_by_frame: dict[int, list[Detection]] = {}
    tracks_by_frame: dict[int, list[TrackRow]] = {}

    if refine_only:
        cap.release()
        detections_by_frame = load_detections_csv(det_path)
        tracks_by_frame = load_mot_tracks(mot_path)
    else:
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
        embedder = None
        if use_reid:
            embedder = ReIDEmbedder(
                model_name=reid_cfg["model_name"],
                model_path=resolve_path(reid_cfg["model_path"]),
                device=device,
                image_size=reid_cfg["image_size"],
                embedding_dim=reid_cfg.get("embedding_dim", 512),
            )
        tracker = Deep_EIoU(tracker_cfg, frame_rate=output_fps)

        writer = None
        if bool(cfg["output"].get("write_video", True)):
            fourcc = cv2.VideoWriter_fourcc(*str(cfg["output"].get("fourcc", "mp4v")))
            writer = cv2.VideoWriter(str(video_out_path), fourcc, output_fps, (width, height))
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
                    detections_by_frame[frame_id] = list(detections)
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
                    if embedder is not None:
                        crops = crop_detections(frame, kept_detections)
                        embeddings = embedder.embed_crops(crops) if len(crops) else embedder.empty()
                    else:
                        embeddings = np.empty((0, 0), dtype=np.float32)
                    tracks = tracker.update(det_array, embeddings)

                    for track in tracks:
                        write_mot_row(mot_writer, frame_id, track)
                    tracks_by_frame[frame_id] = [track_to_row(frame_id, track) for track in tracks]
                    if writer is not None:
                        writer.write(draw_tracks(frame.copy(), tracks))
                    progress.update(1)

                frame_buffer.clear()
                frame_numbers.clear()

            source_frame_id = 0
            sampled_frame_id = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                source_frame_id += 1
                if (source_frame_id - 1) % source_frame_stride != 0:
                    continue
                sampled_frame_id += 1
                frame_buffer.append(frame)
                frame_numbers.append(sampled_frame_id)
                if len(frame_buffer) >= batch_size:
                    process_batch()
            process_batch()

        progress.close()
        cap.release()
        if writer is not None:
            writer.release()

    windows = []
    frame_reasons = {}
    sam3_records = []
    sam3_summaries = []
    if bool(sam3_cfg.get("enabled", False)):
        hard_window_result = find_hard_window_result(
            detections_by_frame=detections_by_frame,
            tracks_by_frame=tracks_by_frame,
            total_frames=total_frames,
            cfg=sam3_cfg,
        )
        windows = hard_window_result.windows
        frame_reasons = hard_window_result.frame_reasons
        if windows:
            sam3_runner = Sam3FallbackRunner(
                cfg=sam3_cfg,
                video_path=video_path,
                output_dir=output_dir,
                frame_width=width,
                frame_height=height,
                source_frame_stride=source_frame_stride,
            )
            sam3_records, sam3_summaries = sam3_runner.run(
                windows=windows,
                detections_by_frame=detections_by_frame,
                tracks_by_frame=tracks_by_frame,
            )

    write_sam3_csv(sam3_records, sam3_path)
    sam3_min_fusion_score = float(sam3_cfg.get("sam3_min_fusion_score", 0.7))
    sam3_fusion_policy = str(sam3_cfg.get("sam3_fusion_policy", "hard_frames_only"))
    fused_rows = fuse_tracks(
        tracks_by_frame=tracks_by_frame,
        sam3_records=sam3_records,
        windows=windows,
        total_frames=total_frames,
        frame_reasons=frame_reasons,
        suspicious_fallback_policy=str(sam3_cfg.get("suspicious_fallback_policy", "gap")),
        sam3_fusion_policy=sam3_fusion_policy,
        sam3_min_fusion_score=sam3_min_fusion_score,
    )
    write_mot_rows(fused_rows, fused_mot_path)
    write_fusion_report(
        fusion_report_path,
        windows=windows,
        sam3_records=sam3_records,
        fused_rows=fused_rows,
        summaries=sam3_summaries,
        total_frames=total_frames,
        frame_reasons=frame_reasons,
        sam3_min_fusion_score=sam3_min_fusion_score,
        input_fps=input_fps,
        output_fps=output_fps,
        source_frame_stride=source_frame_stride,
        sam3_fusion_policy=sam3_fusion_policy,
    )
    if bool(cfg["output"].get("write_video", True)):
        draw_fused_tracks_video(
            video_path,
            fused_rows,
            fused_video_out_path,
            output_fps,
            (width, height),
            total_frames=total_frames,
            source_frame_stride=source_frame_stride,
        )

    return output_dir
