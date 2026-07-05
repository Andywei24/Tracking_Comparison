from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAM3_CHECKPOINT = (
    "C:/Users/Andy/.cache/huggingface/hub/models--facebook--sam3/"
    "snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt"
)


DEFAULT_CONFIG: dict[str, Any] = {
    "detector": {
        "model_path": "checkpoints/yolo26l.pt",
        "conf": 0.1,
        "iou": 0.7,
        "imgsz": "native",
        "batch_size": 4,
        "class_ids": None,
        "class_names": ["ball", "sports ball", "soccer ball"],
    },
    "reid": {
        "enabled": False,
        "model_name": "osnet_x1_0",
        "model_path": "checkpoints/sports_model.pth.tar-60",
        "image_size": [256, 128],
        "embedding_dim": 512,
    },
    "tracker": {
        "TRACK_HIGH_THRESH": 0.2,
        "TRACK_LOW_THRESH": 0.02,
        "NEW_TRACK_THRESH": 0.2,
        "TRACK_BUFFER": 60,
        "MATCH_THRESH": 0.8,
        "PROXIMITY_THRESH": 0.5,
        "APPEARANCE_THRESH": 0.25,
        "WITH_REID": False,
        "MIN_BOX_AREA": 4,
    },
    "output": {
        "root": "outputs",
        "write_video": True,
        "fourcc": "mp4v",
        "target_fps": 25,
    },
    "sam3": {
        "enabled": True,
        "mode": "fallback",
        "repo_path": "D:/Thesis/sam3",
        "checkpoint_path": DEFAULT_SAM3_CHECKPOINT,
        "version": "sam3",
        "prompt": "soccer ball",
        "prompt_mode": "text",
        "image_size": 1008,
        "frame_stride": 1,
        "output_prob_thresh": 0.5,
        "min_area": 3,
        "max_area": 25000,
        "window_pre_frames": 30,
        "window_post_frames": 30,
        "merge_gap_frames": 15,
        "trigger_missing_run": 3,
        "trigger_id_switch_enabled": False,
        "trigger_id_switch_window": 30,
        "trigger_id_switch_count": 2,
        "trigger_motion_outlier_enabled": True,
        "motion_history_frames": 8,
        "motion_min_history": 3,
        "motion_max_gap_frames": 5,
        "motion_min_error_px": 80,
        "motion_speed_multiplier": 4.0,
        "motion_box_diag_multiplier": 10.0,
        "trigger_box_outlier_enabled": True,
        "box_area_ratio_max": 5.0,
        "box_area_ratio_min": 0.2,
        "box_aspect_ratio_min": 0.25,
        "box_aspect_ratio_max": 4.0,
        "suspicious_fallback_policy": "gap",
        "sam3_fusion_policy": "hard_frames_only",
        "sam3_min_fusion_score": 0.7,
        "max_objects": 1,
        "compile": False,
        "use_fa3": False,
    },
}


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = resolve_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_update(DEFAULT_CONFIG, user_cfg)
    validate_config(cfg)
    return cfg


def resolve_path(path: str | Path, base: Path = REPO_ROOT) -> Path:
    value = Path(path)
    return value if value.is_absolute() else base / value


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def validate_config(cfg: dict[str, Any]) -> None:
    detector = cfg["detector"]
    reid = cfg["reid"]
    tracker = cfg["tracker"]
    output = cfg["output"]
    sam3 = cfg.get("sam3", {})

    model_path = resolve_path(detector["model_path"])
    if not model_path.is_file():
        raise FileNotFoundError(
            "YOLO26l checkpoint not found. Set detector.model_path in the config: "
            f"{model_path}"
        )

    if bool(tracker.get("WITH_REID", False)):
        if not bool(reid.get("enabled", True)):
            raise ValueError("tracker.WITH_REID is true, so reid.enabled must also be true.")
        reid_path = resolve_path(reid["model_path"])
        if not reid_path.is_file():
            raise FileNotFoundError(
                "ReID checkpoint not found. Set reid.model_path in the config: "
                f"{reid_path}"
            )

    if int(detector.get("batch_size", 1)) < 1:
        raise ValueError("detector.batch_size must be >= 1")
    if float(detector.get("conf", 0.1)) < 0:
        raise ValueError("detector.conf must be >= 0")
    target_fps = output.get("target_fps")
    if target_fps not in (None, "") and float(target_fps) <= 0:
        raise ValueError("output.target_fps must be > 0")

    if bool(sam3.get("enabled", False)):
        if str(sam3.get("mode", "fallback")).lower() != "fallback":
            raise ValueError("sam3.mode must be 'fallback'")
        repo_path = Path(str(sam3["repo_path"]))
        if not repo_path.is_dir():
            raise FileNotFoundError(f"SAM3 repo path not found: {repo_path}")
        checkpoint_path = sam3.get("checkpoint_path")
        if checkpoint_path and not Path(str(checkpoint_path)).is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint_path}")
        image_size = int(sam3.get("image_size", 1008))
        if image_size <= 0 or image_size % 14 != 0:
            raise ValueError("sam3.image_size must be positive and divisible by 14")
        for key in (
            "frame_stride",
            "window_pre_frames",
            "window_post_frames",
            "merge_gap_frames",
            "trigger_missing_run",
            "max_objects",
        ):
            if int(sam3.get(key, 1)) < 1 and key not in {"window_pre_frames", "window_post_frames"}:
                raise ValueError(f"sam3.{key} must be >= 1")
            if key in {"window_pre_frames", "window_post_frames"} and int(sam3.get(key, 0)) < 0:
                raise ValueError(f"sam3.{key} must be >= 0")
        if int(sam3.get("min_area", 0)) < 0 or int(sam3.get("max_area", 0)) < 0:
            raise ValueError("sam3 min_area and max_area must be >= 0")
