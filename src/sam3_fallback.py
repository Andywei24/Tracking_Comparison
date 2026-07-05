from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .detectors import Detection


@dataclass(frozen=True)
class TrackRow:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def aspect_ratio(self) -> float:
        return self.w / self.h if self.h > 0 else 0.0

    @property
    def diagonal(self) -> float:
        return float(np.hypot(self.w, self.h))


@dataclass(frozen=True)
class Sam3Window:
    start_frame: int
    end_frame: int
    reasons: tuple[str, ...]

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass
class HardWindowResult:
    windows: list[Sam3Window]
    frame_reasons: dict[int, tuple[str, ...]]

    @property
    def suspicious_frames(self) -> set[int]:
        suspicious_reasons = {"motion_outlier", "box_outlier"}
        return {
            frame
            for frame, reasons in self.frame_reasons.items()
            if suspicious_reasons.intersection(reasons)
        }


@dataclass
class Sam3Record:
    frame: int
    detected: bool
    source_window: int
    obj_id: int | None = None
    score: float | None = None
    cx: float | None = None
    cy: float | None = None
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None
    mask_area: int | None = None


@dataclass(frozen=True)
class Sam3Candidate:
    obj_id: int
    score: float
    cx: float
    cy: float
    x: float
    y: float
    w: float
    h: float
    mask_area: int


def track_to_row(frame_id: int, track: Any) -> TrackRow:
    x, y, w, h = [float(value) for value in track.last_tlwh]
    return TrackRow(
        frame=int(frame_id),
        track_id=int(track.track_id),
        x=x,
        y=y,
        w=w,
        h=h,
        score=float(track.score),
    )


def write_track_row(writer: csv.writer, row: TrackRow, track_id: int | None = None) -> None:
    writer.writerow(
        [
            int(row.frame),
            int(row.track_id if track_id is None else track_id),
            f"{float(row.x):.2f}",
            f"{float(row.y):.2f}",
            f"{float(row.w):.2f}",
            f"{float(row.h):.2f}",
            f"{float(row.score):.4f}",
            -1,
            -1,
            -1,
        ]
    )


def best_track(rows: Sequence[TrackRow]) -> TrackRow | None:
    return max(rows, key=lambda row: row.score) if rows else None


def best_detection(detections: Sequence[Detection]) -> Detection | None:
    return max(detections, key=lambda det: det.score) if detections else None


def contiguous_runs(frames: Iterable[int]) -> list[tuple[int, int]]:
    sorted_frames = sorted(set(frames))
    if not sorted_frames:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = sorted_frames[0]
    for frame in sorted_frames[1:]:
        if frame == prev + 1:
            prev = frame
            continue
        runs.append((start, prev))
        start = prev = frame
    runs.append((start, prev))
    return runs


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float32))) if values else 0.0


def _best_track_by_frame(tracks_by_frame: dict[int, list[TrackRow]], total_frames: int) -> dict[int, TrackRow]:
    rows: dict[int, TrackRow] = {}
    for frame in range(1, total_frames + 1):
        row = best_track(tracks_by_frame.get(frame, []))
        if row is not None:
            rows[frame] = row
    return rows


def _add_id_switch_reasons(
    trigger_reasons: dict[int, set[str]],
    tracks_by_frame: dict[int, list[TrackRow]],
    total_frames: int,
    cfg: dict[str, Any],
) -> None:
    if bool(cfg.get("trigger_id_switch_enabled", False)):
        switch_window = int(cfg.get("trigger_id_switch_window", 30))
        switch_count = int(cfg.get("trigger_id_switch_count", 2))
        recent_switches: list[int] = []
        previous_row: TrackRow | None = None
        for frame in range(1, total_frames + 1):
            row = best_track(tracks_by_frame.get(frame, []))
            if row is None:
                continue
            if previous_row is not None and row.track_id != previous_row.track_id:
                recent_switches.append(frame)
                recent_switches = [value for value in recent_switches if frame - value <= switch_window]
                if len(recent_switches) >= switch_count:
                    for value in recent_switches:
                        trigger_reasons[value].add("id_switch")
            previous_row = row


def _add_track_outlier_reasons(
    trigger_reasons: dict[int, set[str]],
    tracks_by_frame: dict[int, list[TrackRow]],
    total_frames: int,
    cfg: dict[str, Any],
) -> None:
    if not bool(cfg.get("trigger_motion_outlier_enabled", True)) and not bool(
        cfg.get("trigger_box_outlier_enabled", True)
    ):
        return

    best_rows = _best_track_by_frame(tracks_by_frame, total_frames)
    history_frames = int(cfg.get("motion_history_frames", 8))
    min_history = int(cfg.get("motion_min_history", 3))
    max_gap = int(cfg.get("motion_max_gap_frames", 5))
    min_error_px = float(cfg.get("motion_min_error_px", 80))
    speed_multiplier = float(cfg.get("motion_speed_multiplier", 4.0))
    diag_multiplier = float(cfg.get("motion_box_diag_multiplier", 10.0))
    area_ratio_max = float(cfg.get("box_area_ratio_max", 5.0))
    area_ratio_min = float(cfg.get("box_area_ratio_min", 0.2))
    aspect_min = float(cfg.get("box_aspect_ratio_min", 0.25))
    aspect_max = float(cfg.get("box_aspect_ratio_max", 4.0))

    trusted: list[TrackRow] = []
    for frame in range(1, total_frames + 1):
        row = best_rows.get(frame)
        if row is None:
            continue

        trusted = [item for item in trusted if frame - item.frame <= history_frames]
        enough_history = len(trusted) >= min_history
        recent_gap_ok = bool(trusted) and frame - trusted[-1].frame <= max_gap
        current_reasons: set[str] = set()

        if bool(cfg.get("trigger_motion_outlier_enabled", True)) and enough_history and recent_gap_ok:
            velocities = []
            for prev, curr in zip(trusted, trusted[1:]):
                gap = curr.frame - prev.frame
                if gap > 0:
                    velocities.append(((curr.cx - prev.cx) / gap, (curr.cy - prev.cy) / gap))
            if velocities:
                vx = _median([value[0] for value in velocities])
                vy = _median([value[1] for value in velocities])
                frame_gap = max(1, frame - trusted[-1].frame)
                expected_x = trusted[-1].cx + vx * frame_gap
                expected_y = trusted[-1].cy + vy * frame_gap
                error = float(np.hypot(row.cx - expected_x, row.cy - expected_y))
                recent_speed = _median([float(np.hypot(vx_item, vy_item)) for vx_item, vy_item in velocities])
                median_diag = _median([item.diagonal for item in trusted])
                threshold = max(
                    min_error_px,
                    speed_multiplier * recent_speed * frame_gap,
                    diag_multiplier * median_diag,
                )
                if error > threshold:
                    current_reasons.add("motion_outlier")

        if bool(cfg.get("trigger_box_outlier_enabled", True)) and enough_history:
            median_area = _median([item.area for item in trusted if item.area > 0])
            area_ratio = row.area / median_area if median_area > 0 else 1.0
            if area_ratio > area_ratio_max or area_ratio < area_ratio_min:
                current_reasons.add("box_outlier")
            if row.aspect_ratio < aspect_min or row.aspect_ratio > aspect_max:
                current_reasons.add("box_outlier")

        if current_reasons:
            trigger_reasons[frame].update(current_reasons)
            continue
        trusted.append(row)


def _windows_from_reasons(
    trigger_reasons: dict[int, set[str]],
    total_frames: int,
    cfg: dict[str, Any],
) -> list[Sam3Window]:
    if not trigger_reasons:
        return []

    pre = int(cfg.get("window_pre_frames", 30))
    post = int(cfg.get("window_post_frames", 30))
    merge_gap = int(cfg.get("merge_gap_frames", 15))
    expanded = []
    for frame, reasons in sorted(trigger_reasons.items()):
        expanded.append(
            Sam3Window(
                start_frame=max(1, frame - pre),
                end_frame=min(total_frames, frame + post),
                reasons=tuple(sorted(reasons)),
            )
        )

    merged: list[Sam3Window] = []
    for window in expanded:
        if not merged or window.start_frame > merged[-1].end_frame + merge_gap:
            merged.append(window)
            continue
        prev = merged[-1]
        reasons = tuple(sorted(set(prev.reasons) | set(window.reasons)))
        merged[-1] = Sam3Window(
            start_frame=prev.start_frame,
            end_frame=max(prev.end_frame, window.end_frame),
            reasons=reasons,
        )
    return merged


def find_hard_window_result(
    detections_by_frame: dict[int, list[Detection]],
    tracks_by_frame: dict[int, list[TrackRow]],
    total_frames: int,
    cfg: dict[str, Any],
) -> HardWindowResult:
    trigger_reasons: dict[int, set[str]] = defaultdict(set)
    missing_run_len = int(cfg.get("trigger_missing_run", 3))

    no_detection_frames = [
        frame for frame in range(1, total_frames + 1) if not detections_by_frame.get(frame)
    ]
    for start, end in contiguous_runs(no_detection_frames):
        if end - start + 1 >= missing_run_len:
            for frame in range(start, end + 1):
                trigger_reasons[frame].add("no_detection_run")

    for frame in range(1, total_frames + 1):
        if detections_by_frame.get(frame) and not tracks_by_frame.get(frame):
            trigger_reasons[frame].add("detection_without_track")

    _add_id_switch_reasons(trigger_reasons, tracks_by_frame, total_frames, cfg)
    _add_track_outlier_reasons(trigger_reasons, tracks_by_frame, total_frames, cfg)

    frame_reasons = {
        frame: tuple(sorted(reasons))
        for frame, reasons in sorted(trigger_reasons.items())
    }
    windows = _windows_from_reasons(trigger_reasons, total_frames, cfg)
    return HardWindowResult(windows=windows, frame_reasons=frame_reasons)


def find_hard_windows(
    detections_by_frame: dict[int, list[Detection]],
    tracks_by_frame: dict[int, list[TrackRow]],
    total_frames: int,
    cfg: dict[str, Any],
) -> list[Sam3Window]:
    return find_hard_window_result(detections_by_frame, tracks_by_frame, total_frames, cfg).windows


def normalize_box_xywh(x: float, y: float, w: float, h: float, width: int, height: int) -> list[float]:
    x = max(0.0, min(float(width), float(x)))
    y = max(0.0, min(float(height), float(y)))
    w = max(0.0, min(float(width) - x, float(w)))
    h = max(0.0, min(float(height) - y, float(h)))
    return [x / width, y / height, w / width, h / height]


def find_anchor_box(
    window: Sam3Window,
    detections_by_frame: dict[int, list[Detection]],
    tracks_by_frame: dict[int, list[TrackRow]],
    frame_width: int,
    frame_height: int,
    search_frames: int = 120,
) -> list[float] | None:
    start = max(1, window.start_frame - search_frames)
    for frame in range(window.start_frame - 1, start - 1, -1):
        row = best_track(tracks_by_frame.get(frame, []))
        if row is not None:
            return normalize_box_xywh(row.x, row.y, row.w, row.h, frame_width, frame_height)
        det = best_detection(detections_by_frame.get(frame, []))
        if det is not None:
            return normalize_box_xywh(det.x1, det.y1, det.width, det.height, frame_width, frame_height)
    for frame in range(window.start_frame, min(window.end_frame, window.start_frame + search_frames) + 1):
        det = best_detection(detections_by_frame.get(frame, []))
        if det is not None:
            return normalize_box_xywh(det.x1, det.y1, det.width, det.height, frame_width, frame_height)
    return None


def build_sam3_prompt_request(
    session_id: str,
    frame_index: int,
    output_prob_thresh: float,
    anchor_box: list[float] | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    mode = str(cfg.get("prompt_mode", "text")).lower()
    if mode not in {"text", "box", "auto"}:
        mode = "text"

    request: dict[str, Any] = {
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": frame_index,
        "output_prob_thresh": output_prob_thresh,
    }
    if mode in {"box", "auto"} and anchor_box is not None:
        request["bounding_boxes"] = [anchor_box]
        request["bounding_box_labels"] = [1]
        return request

    request["text"] = str(cfg.get("prompt", "soccer ball"))
    return request


def cache_has_expected_frames(cache_dir: Path, count: int) -> bool:
    if not cache_dir.exists():
        return False
    return len(list(cache_dir.glob("*.jpg"))) == count and (count == 0 or (cache_dir / f"{count - 1:05d}.jpg").exists())


def extract_frame_window(
    video_path: Path,
    cache_dir: Path,
    start_frame_id: int,
    count: int,
    frame_stride: int,
    jpeg_quality: int = 95,
) -> None:
    if count <= 0:
        raise ValueError("No frames selected for SAM3 inference.")
    if cache_has_expected_frames(cache_dir, count):
        return
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for SAM3 frame extraction: {video_path}")
    start_zero_based = start_frame_id - 1
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    written = 0
    for rel_idx in range(count):
        source_frame_idx = start_zero_based + rel_idx * frame_stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        if not cv2.imwrite(str(cache_dir / f"{rel_idx:05d}.jpg"), frame, params):
            cap.release()
            raise RuntimeError(f"Failed to write SAM3 frame cache image: {cache_dir}")
        written += 1
    cap.release()
    if written != count:
        raise RuntimeError(f"Expected {count} cached SAM3 frames, wrote {written}.")


def to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value)


def normalize_masks(binary_masks: np.ndarray | None) -> np.ndarray | None:
    if binary_masks is None:
        return None
    masks = np.asarray(binary_masks)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3:
        raise ValueError(f"Expected SAM3 masks with shape [N,H,W], got {masks.shape}")
    return masks.astype(bool)


def mask_bbox_xywh(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x0 = float(xs.min())
    y0 = float(ys.min())
    x1 = float(xs.max() + 1)
    y1 = float(ys.max() + 1)
    return x0, y0, x1 - x0, y1 - y0


def outputs_to_candidates(outputs: dict[str, Any], frame_width: int, frame_height: int, cfg: dict[str, Any]) -> list[Sam3Candidate]:
    obj_ids = to_numpy(outputs.get("out_obj_ids"))
    masks = normalize_masks(to_numpy(outputs.get("out_binary_masks")))
    boxes = to_numpy(outputs.get("out_boxes_xywh"))
    probs = to_numpy(outputs.get("out_probs"))

    if obj_ids is None or len(obj_ids) == 0:
        return []

    min_area = int(cfg.get("min_area", 3))
    max_area_cfg = int(cfg.get("max_area", 25000))
    max_area = None if max_area_cfg == 0 else max_area_cfg
    candidates: list[Sam3Candidate] = []

    for idx, raw_obj_id in enumerate(obj_ids):
        mask = masks[idx] if masks is not None and idx < len(masks) else None
        mask_area = int(mask.sum()) if mask is not None else 0

        if boxes is not None and idx < len(boxes):
            bx, by, bw, bh = [float(value) for value in boxes[idx]]
            if 0.0 <= bx <= 1.5 and 0.0 <= by <= 1.5 and bw <= 1.5 and bh <= 1.5:
                x = bx * frame_width
                y = by * frame_height
                w = bw * frame_width
                h = bh * frame_height
            else:
                x, y, w, h = bx, by, bw, bh
        elif mask is not None:
            bbox = mask_bbox_xywh(mask)
            if bbox is None:
                continue
            x, y, w, h = bbox
        else:
            continue

        if mask_area <= 0:
            mask_area = int(round(max(w, 0.0) * max(h, 0.0)))
        if mask_area < min_area:
            continue
        if max_area is not None and mask_area > max_area:
            continue

        if mask is not None and mask.any():
            ys, xs = np.where(mask)
            cx = float(xs.mean())
            cy = float(ys.mean())
        else:
            cx = x + w / 2.0
            cy = y + h / 2.0

        score = float(probs[idx]) if probs is not None and idx < len(probs) else 0.0
        candidates.append(
            Sam3Candidate(
                obj_id=int(raw_obj_id),
                score=score,
                cx=cx,
                cy=cy,
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                mask_area=mask_area,
            )
        )
    return candidates


def choose_primary_candidate(
    candidates: Sequence[Sam3Candidate],
    primary_obj_id: int | None,
    last_center: tuple[float, float] | None,
) -> Sam3Candidate | None:
    if not candidates:
        return None
    if primary_obj_id is not None:
        same_id = [candidate for candidate in candidates if candidate.obj_id == primary_obj_id]
        if same_id:
            return max(same_id, key=lambda candidate: candidate.score)
    if last_center is not None:
        lx, ly = last_center
        return min(candidates, key=lambda candidate: ((candidate.cx - lx) ** 2 + (candidate.cy - ly) ** 2, -candidate.score))
    return max(candidates, key=lambda candidate: candidate.score)


def candidate_to_record(candidate: Sam3Candidate | None, frame_id: int, source_window: int) -> Sam3Record:
    if candidate is None:
        return Sam3Record(frame=frame_id, detected=False, source_window=source_window)
    return Sam3Record(
        frame=frame_id,
        detected=True,
        source_window=source_window,
        obj_id=candidate.obj_id,
        score=candidate.score,
        cx=candidate.cx,
        cy=candidate.cy,
        x=candidate.x,
        y=candidate.y,
        w=candidate.w,
        h=candidate.h,
        mask_area=candidate.mask_area,
    )


class Sam3FallbackRunner:
    def __init__(
        self,
        cfg: dict[str, Any],
        video_path: Path,
        output_dir: Path,
        frame_width: int,
        frame_height: int,
        source_frame_stride: int = 1,
    ) -> None:
        self.cfg = cfg
        self.video_path = video_path
        self.output_dir = output_dir
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.source_frame_stride = max(1, int(source_frame_stride))

    def _configure_runtime(self) -> None:
        repo_path = str(Path(self.cfg["repo_path"]))
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        os.environ.setdefault("USE_PERFLIB", "1")
        if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
            username = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(os.environ.get("TEMP", ".")) / f"torchinductor_cache_{username}")

    def _build_predictor(self):
        import torch
        from sam3 import build_sam3_predictor

        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 fallback requires CUDA, but torch.cuda.is_available() is false.")

        build_kwargs = {
            "version": self.cfg.get("version", "sam3"),
            "compile": bool(self.cfg.get("compile", False)),
            "async_loading_frames": False,
            "use_fa3": bool(self.cfg.get("use_fa3", False)),
            "use_rope_real": bool(self.cfg.get("use_fa3", False)),
            "max_num_objects": int(self.cfg.get("max_objects", 1)),
            "image_size": int(self.cfg.get("image_size", 1008)),
        }
        checkpoint_path = self.cfg.get("checkpoint_path")
        if checkpoint_path:
            build_kwargs["checkpoint_path"] = str(Path(checkpoint_path))
        return build_sam3_predictor(**build_kwargs)

    def run(
        self,
        windows: Sequence[Sam3Window],
        detections_by_frame: dict[int, list[Detection]],
        tracks_by_frame: dict[int, list[TrackRow]],
    ) -> tuple[list[Sam3Record], list[dict[str, Any]]]:
        if not windows:
            return [], []

        self._configure_runtime()
        import torch

        predictor = self._build_predictor()
        records: list[Sam3Record] = []
        summaries: list[dict[str, Any]] = []
        frame_stride = int(self.cfg.get("frame_stride", 1))
        output_prob_thresh = float(self.cfg.get("output_prob_thresh", 0.5))
        started_at = time.time()

        try:
            for window_idx, window in enumerate(windows):
                sampled_count = (window.frame_count + frame_stride - 1) // frame_stride
                cache_dir = (
                    self.output_dir
                    / "sam3_frame_cache"
                    / (
                        f"start_{window.start_frame:06d}_count_{sampled_count:06d}"
                        f"_stride_{frame_stride:03d}_srcstride_{self.source_frame_stride:03d}"
                    )
                )
                extract_frame_window(
                    self.video_path,
                    cache_dir=cache_dir,
                    start_frame_id=1 + (window.start_frame - 1) * self.source_frame_stride,
                    count=sampled_count,
                    frame_stride=frame_stride * self.source_frame_stride,
                )
                anchor_box = find_anchor_box(
                    window,
                    detections_by_frame=detections_by_frame,
                    tracks_by_frame=tracks_by_frame,
                    frame_width=self.frame_width,
                    frame_height=self.frame_height,
                )

                session_id = None
                primary_obj_id: int | None = None
                last_center: tuple[float, float] | None = None
                detected_frames = 0
                try:
                    response = predictor.handle_request({"type": "start_session", "resource_path": str(cache_dir)})
                    session_id = response["session_id"]
                    prompt_request = build_sam3_prompt_request(
                        session_id=session_id,
                        frame_index=0,
                        output_prob_thresh=output_prob_thresh,
                        anchor_box=anchor_box,
                        cfg=self.cfg,
                    )
                    predictor.handle_request(prompt_request)

                    stream_request = {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": "forward",
                        "start_frame_index": 0,
                        "max_frame_num_to_track": sampled_count,
                        "output_prob_thresh": output_prob_thresh,
                    }
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        for response in predictor.handle_stream_request(stream_request):
                            session_frame_idx = response.get("frame_index")
                            if session_frame_idx is None:
                                continue
                            frame_id = window.start_frame + int(session_frame_idx) * frame_stride
                            if frame_id > window.end_frame:
                                continue
                            candidates = outputs_to_candidates(
                                response.get("outputs", {}),
                                frame_width=self.frame_width,
                                frame_height=self.frame_height,
                                cfg=self.cfg,
                            )
                            chosen = choose_primary_candidate(candidates, primary_obj_id, last_center)
                            if chosen is not None:
                                primary_obj_id = chosen.obj_id
                                last_center = (chosen.cx, chosen.cy)
                                detected_frames += 1
                            records.append(candidate_to_record(chosen, frame_id, window_idx))
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                finally:
                    if session_id is not None:
                        predictor.handle_request(
                            {
                                "type": "close_session",
                                "session_id": session_id,
                                "run_gc_collect": True,
                            }
                        )

                summaries.append(
                    {
                        "index": window_idx,
                        "start_frame": window.start_frame,
                        "end_frame": window.end_frame,
                        "frame_stride": frame_stride,
                        "sampled_frames": sampled_count,
                        "detected_frames": detected_frames,
                        "reasons": list(window.reasons),
                        "anchor_box_xywh_norm": anchor_box,
                        "prompt_mode": str(self.cfg.get("prompt_mode", "text")),
                        "cache_dir": str(cache_dir),
                    }
                )
        finally:
            if hasattr(predictor, "shutdown"):
                predictor.shutdown()

        summaries.append({"elapsed_sec": round(time.time() - started_at, 3)})
        return records, summaries


def sam3_record_to_track(record: Sam3Record, min_score: float = 0.0) -> TrackRow | None:
    if not record.detected or record.x is None or record.y is None or record.w is None or record.h is None:
        return None
    score = float(record.score if record.score is not None else 0.0)
    if score < min_score:
        return None
    return TrackRow(
        frame=record.frame,
        track_id=1,
        x=record.x,
        y=record.y,
        w=record.w,
        h=record.h,
        score=score,
    )


def fuse_tracks(
    tracks_by_frame: dict[int, list[TrackRow]],
    sam3_records: Sequence[Sam3Record],
    windows: Sequence[Sam3Window],
    total_frames: int,
    frame_reasons: dict[int, tuple[str, ...]] | None = None,
    suspicious_fallback_policy: str = "gap",
    sam3_fusion_policy: str = "hard_frames_only",
    sam3_min_fusion_score: float = 0.7,
) -> list[TrackRow]:
    sam3_by_frame = {
        record.frame: row
        for record in sam3_records
        if (row := sam3_record_to_track(record, min_score=sam3_min_fusion_score)) is not None
    }
    sam3_window_frames: set[int] = set()
    for window in windows:
        sam3_window_frames.update(range(window.start_frame, window.end_frame + 1))
    hard_frames = set((frame_reasons or {}).keys())
    if sam3_fusion_policy == "window":
        sam3_override_frames = sam3_window_frames
    else:
        sam3_override_frames = hard_frames
    suspicious_reasons = {"motion_outlier", "box_outlier"}
    suspicious_frames = {
        frame
        for frame, reasons in (frame_reasons or {}).items()
        if suspicious_reasons.intersection(reasons)
    }
    use_gap_for_suspicious = suspicious_fallback_policy == "gap"
    low_conf_sam3_frames = {
        record.frame
        for record in sam3_records
        if record.detected
        and record.frame in sam3_override_frames
        and record.score is not None
        and float(record.score) < sam3_min_fusion_score
    }

    fused: list[TrackRow] = []
    for frame in range(1, total_frames + 1):
        if frame in sam3_override_frames and frame in sam3_by_frame:
            fused.append(sam3_by_frame[frame])
            continue
        if use_gap_for_suspicious and frame in low_conf_sam3_frames:
            continue
        if use_gap_for_suspicious and frame in suspicious_frames:
            continue
        row = best_track(tracks_by_frame.get(frame, []))
        if row is not None:
            fused.append(TrackRow(frame=frame, track_id=1, x=row.x, y=row.y, w=row.w, h=row.h, score=row.score))
    return fused


def write_sam3_csv(records: Sequence[Sam3Record], path: Path) -> None:
    fieldnames = ["frame", "detected", "source_window", "obj_id", "score", "cx", "cy", "x", "y", "w", "h", "mask_area"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            for key, value in list(row.items()):
                if value is None:
                    row[key] = ""
                elif isinstance(value, float):
                    row[key] = f"{value:.6f}"
            writer.writerow(row)


def write_mot_rows(rows: Sequence[TrackRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in rows:
            write_track_row(writer, row, track_id=1)


def draw_fused_tracks_video(
    video_path: Path,
    rows: Sequence[TrackRow],
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
    total_frames: int | None = None,
    source_frame_stride: int = 1,
) -> None:
    rows_by_frame = {row.frame: row for row in rows}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for fused annotation: {video_path}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create fused annotated video: {output_path}")

    source_frame_stride = max(1, int(source_frame_stride))
    frame_id = 0
    trail: list[tuple[int, int]] = []
    last_trail_frame: int | None = None
    last_trail_point: tuple[int, int] | None = None
    max_gap_frames = 2
    max_jump_px = 160.0
    while total_frames is None or frame_id < total_frames:
        source_frame_idx = frame_id * source_frame_stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        row = rows_by_frame.get(frame_id)
        if row is not None:
            x1 = int(round(row.x))
            y1 = int(round(row.y))
            x2 = int(round(row.x + row.w))
            y2 = int(round(row.y + row.h))
            cx = int(round(row.x + row.w / 2.0))
            cy = int(round(row.y + row.h / 2.0))
            if (
                last_trail_frame is None
                or last_trail_point is None
                or frame_id - last_trail_frame > max_gap_frames
                or float(np.hypot(cx - last_trail_point[0], cy - last_trail_point[1])) > max_jump_px
            ):
                trail = []
            trail.append((cx, cy))
            trail = trail[-30:]
            for idx in range(1, len(trail)):
                cv2.line(frame, trail[idx - 1], trail[idx], (0, 160, 255), 2, cv2.LINE_AA)
            last_trail_frame = frame_id
            last_trail_point = (cx, cy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"ball #1 {row.score:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        writer.write(frame)

    writer.release()
    cap.release()


def write_fusion_report(
    path: Path,
    windows: Sequence[Sam3Window],
    sam3_records: Sequence[Sam3Record],
    fused_rows: Sequence[TrackRow],
    summaries: Sequence[dict[str, Any]],
    total_frames: int,
    frame_reasons: dict[int, tuple[str, ...]] | None = None,
    sam3_min_fusion_score: float = 0.7,
    input_fps: float | None = None,
    output_fps: float | None = None,
    source_frame_stride: int = 1,
    sam3_fusion_policy: str = "hard_frames_only",
) -> None:
    frame_reasons = frame_reasons or {}
    reason_counts = Counter(reason for reasons in frame_reasons.values() for reason in reasons)
    suspicious_reasons = {"motion_outlier", "box_outlier"}
    suspicious_frames = {
        frame
        for frame, reasons in frame_reasons.items()
        if suspicious_reasons.intersection(reasons)
    }
    fused_frames = {row.frame for row in fused_rows}
    report = {
        "total_frames": total_frames,
        "input_fps": input_fps,
        "output_fps": output_fps,
        "source_frame_stride": source_frame_stride,
        "sam3_fusion_policy": sam3_fusion_policy,
        "windows": [asdict(window) for window in windows],
        "hard_frame_reason_counts": dict(sorted(reason_counts.items())),
        "hard_frame_reasons": {str(frame): list(reasons) for frame, reasons in sorted(frame_reasons.items())},
        "suspicious_frames": len(suspicious_frames),
        "suspicious_gap_frames": len(suspicious_frames - fused_frames),
        "sam3_rows": len(sam3_records),
        "sam3_detected_rows": sum(1 for record in sam3_records if record.detected),
        "sam3_min_fusion_score": sam3_min_fusion_score,
        "sam3_low_confidence_rows": sum(
            1
            for record in sam3_records
            if record.detected
            and record.score is not None
            and float(record.score) < sam3_min_fusion_score
        ),
        "fused_rows": len(fused_rows),
        "fused_track_ids": sorted(Counter(row.track_id for row in fused_rows)),
        "sam3_summaries": list(summaries),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
