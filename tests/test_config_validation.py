from pathlib import Path

import pytest
import yaml

from src.config import load_config


def test_config_validation_reports_missing_yolo_checkpoint(tmp_path: Path):
    config = {
        "detector": {"model_path": str(tmp_path / "missing_yolo26l.pt")},
        "reid": {"model_path": str(tmp_path / "missing_reid.pth")},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="YOLO26l checkpoint not found"):
        load_config(config_path)


def test_config_validation_reports_missing_reid_checkpoint(tmp_path: Path):
    yolo_path = tmp_path / "yolo26l.pt"
    yolo_path.write_bytes(b"placeholder")
    config = {
        "detector": {"model_path": str(yolo_path)},
        "reid": {
            "enabled": True,
            "model_path": str(tmp_path / "missing_reid.pth"),
        },
        "tracker": {"WITH_REID": True},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="ReID checkpoint not found"):
        load_config(config_path)


def test_config_validation_allows_missing_reid_checkpoint_when_disabled(tmp_path: Path):
    yolo_path = tmp_path / "yolo26l.pt"
    yolo_path.write_bytes(b"placeholder")
    config = {
        "detector": {"model_path": str(yolo_path)},
        "reid": {
            "enabled": False,
            "model_path": str(tmp_path / "missing_reid.pth"),
        },
        "tracker": {"WITH_REID": False},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cfg = load_config(config_path)

    assert cfg["tracker"]["WITH_REID"] is False
