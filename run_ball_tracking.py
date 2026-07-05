#!/usr/bin/env python
from __future__ import annotations

import argparse

from src.config import choose_device, load_config
from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO26l ball detection with Deep-EIoU tracking.")
    parser.add_argument("--video", required=True, help="Input football match video path.")
    parser.add_argument(
        "--config",
        default="configs/yolo26l_deep_eiou_ball.yaml",
        help="Pipeline YAML config.",
    )
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda, cuda:0.")
    parser.add_argument("--output-dir", default=None, help="Override output root directory.")
    parser.add_argument(
        "--refine-only",
        action="store_true",
        help="Skip YOLO/Deep-EIoU and reuse existing detections.csv and tracks_mot.txt from the output folder.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    device = choose_device(args.device)
    output_dir = run_pipeline(args.video, cfg, str(device), args.output_dir, refine_only=args.refine_only)
    print(f"Saved results to: {output_dir}")
    print(f"MOT tracks: {output_dir / 'tracks_mot.txt'}")
    print(f"Fused MOT tracks: {output_dir / 'tracks_fused_mot.txt'}")
    print(f"Detections: {output_dir / 'detections.csv'}")
    print(f"SAM3 tracks: {output_dir / 'sam3_tracks.csv'}")
    print(f"Fusion report: {output_dir / 'fusion_report.json'}")
    if cfg["output"].get("write_video", True):
        print(f"Annotated video: {output_dir / 'annotated.mp4'}")
        print(f"Fused annotated video: {output_dir / 'annotated_fused.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
