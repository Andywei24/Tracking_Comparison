#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2


def parse_frame_spec(spec: str) -> list[int]:
    frames: set[int] = set()
    if not spec:
        return []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = [int(value.strip()) for value in part.split("-", 1)]
            frames.update(range(min(start, end), max(start, end) + 1))
        else:
            frames.add(int(part))
    return sorted(frames)


def compact_runs(frames: list[int], limit: int = 12) -> str:
    if not frames:
        return "none"
    runs = []
    start = prev = frames[0]
    for frame in frames[1:]:
        if frame == prev + 1:
            prev = frame
            continue
        runs.append((start, prev))
        start = prev = frame
    runs.append((start, prev))

    labels = [str(a) if a == b else f"{a}-{b}" for a, b in runs[:limit]]
    if len(runs) > limit:
        labels.append(f"... +{len(runs) - limit} runs")
    return ", ".join(labels)


def read_detections(path: Path) -> dict[int, list[dict[str, float | str]]]:
    by_frame: dict[int, list[dict[str, float | str]]] = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            by_frame[frame].append(
                {
                    "x1": float(row["x1"]),
                    "y1": float(row["y1"]),
                    "x2": float(row["x2"]),
                    "y2": float(row["y2"]),
                    "score": float(row["score"]),
                    "class_name": row["class_name"],
                }
            )
    return by_frame


def read_tracks(path: Path) -> dict[int, list[dict[str, float | int]]]:
    by_frame: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(row[0])
            x, y, w, h = [float(value) for value in row[2:6]]
            by_frame[frame].append(
                {
                    "track_id": int(row[1]),
                    "x1": x,
                    "y1": y,
                    "x2": x + w,
                    "y2": y + h,
                    "score": float(row[6]),
                }
            )
    return by_frame


def draw_box(frame, box, color, label: str) -> None:
    x1, y1, x2, y2 = [int(round(float(box[key]))) for key in ("x1", "y1", "x2", "y2")]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame,
        label,
        (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )


def export_debug_frames(
    video_path: Path,
    output_dir: Path,
    frames: list[int],
    detections: dict[int, list[dict[str, float | str]]],
    tracks: dict[int, list[dict[str, float | int]]],
) -> None:
    if not frames:
        return
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(frames)
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if frame_id not in wanted:
            continue

        for det in detections.get(frame_id, []):
            draw_box(frame, det, (0, 255, 0), f"det {float(det['score']):.2f}")
        for track in tracks.get(frame_id, []):
            draw_box(frame, track, (0, 220, 255), f"trk {int(track['track_id'])} {float(track['score']):.2f}")

        status = f"frame {frame_id}: det={len(detections.get(frame_id, []))}, track={len(tracks.get(frame_id, []))}"
        cv2.putText(frame, status, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imwrite(str(output_dir / f"frame_{frame_id:06d}.jpg"), frame)

    cap.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare raw detector rows against tracker MOT rows.")
    parser.add_argument("--output-dir", required=True, help="Folder containing detections.csv and tracks_mot.txt.")
    parser.add_argument("--video", default=None, help="Optional source video for debug frame export.")
    parser.add_argument("--total-frames", type=int, default=None, help="Override total frame count.")
    parser.add_argument("--frames", default="", help="Frames/ranges to export, e.g. 930-940,978.")
    parser.add_argument("--export-dir", default=None, help="Debug image output folder.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    detections = read_detections(output_dir / "detections.csv")
    tracks = read_tracks(output_dir / "tracks_mot.txt")

    total_frames = args.total_frames
    if total_frames is None and args.video:
        cap = cv2.VideoCapture(str(args.video))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
    if total_frames is None:
        total_frames = max([0, *detections.keys(), *tracks.keys()])

    frame_ids = list(range(1, total_frames + 1))
    no_detection = [frame for frame in frame_ids if len(detections.get(frame, [])) == 0]
    detection_no_track = [
        frame for frame in frame_ids if len(detections.get(frame, [])) > 0 and len(tracks.get(frame, [])) == 0
    ]
    track_no_detection = [
        frame for frame in frame_ids if len(detections.get(frame, [])) == 0 and len(tracks.get(frame, [])) > 0
    ]

    scores = [float(det["score"]) for frame_dets in detections.values() for det in frame_dets]
    track_ids = Counter(int(track["track_id"]) for frame_tracks in tracks.values() for track in frame_tracks)

    print(f"Output dir: {output_dir}")
    print(f"Frames: {total_frames}")
    print(f"Detection rows: {sum(len(v) for v in detections.values())}")
    print(f"Track rows: {sum(len(v) for v in tracks.values())}")
    print(f"Frames with detections: {len(detections)}")
    print(f"Frames with tracks: {len(tracks)}")
    print(f"No raw detection frames: {len(no_detection)} ({compact_runs(no_detection)})")
    print(f"Detection but no track frames: {len(detection_no_track)} ({compact_runs(detection_no_track)})")
    print(f"Track but no detection frames: {len(track_no_detection)} ({compact_runs(track_no_detection)})")
    if scores:
        print(f"Detector score min/mean/max: {min(scores):.4f}/{sum(scores) / len(scores):.4f}/{max(scores):.4f}")
    if track_ids:
        print(f"Track IDs: {len(track_ids)}; longest track length: {max(track_ids.values())}")

    export_frames = parse_frame_spec(args.frames)
    if export_frames:
        if not args.video:
            raise ValueError("--video is required when --frames is used")
        export_dir = Path(args.export_dir) if args.export_dir else output_dir / "diagnostics"
        export_debug_frames(Path(args.video), export_dir, export_frames, detections, tracks)
        print(f"Debug frames written to: {export_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
