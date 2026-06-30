from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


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
        "enabled": True,
        "model_name": "osnet_x1_0",
        "model_path": (
            "checkpoints/"
            "osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_"
            "fb10_softmax_labelsmooth_flip.pth"
        ),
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
        "WITH_REID": True,
        "MIN_BOX_AREA": 4,
    },
    "output": {
        "root": "outputs",
        "write_video": True,
        "fourcc": "mp4v",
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

    model_path = resolve_path(detector["model_path"])
    if not model_path.is_file():
        raise FileNotFoundError(
            "YOLO26l checkpoint not found. Set detector.model_path in the config: "
            f"{model_path}"
        )

    if bool(tracker.get("WITH_REID", True)):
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
