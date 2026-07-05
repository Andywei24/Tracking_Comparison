from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import load_config
from src.detectors import Detection
from src.sam3_fallback import (
    Sam3Record,
    Sam3Window,
    TrackRow,
    build_sam3_prompt_request,
    find_hard_window_result,
    find_hard_windows,
    fuse_tracks,
    outputs_to_candidates,
)


def det(frame: int, score: float = 0.8) -> Detection:
    return Detection(
        frame=frame,
        x1=10.0,
        y1=20.0,
        x2=18.0,
        y2=28.0,
        score=score,
        class_id=0,
        class_name="item",
    )


def row(
    frame: int,
    track_id: int = 7,
    score: float = 0.8,
    x: float = 10.0,
    y: float = 20.0,
    w: float = 8.0,
    h: float = 8.0,
) -> TrackRow:
    return TrackRow(frame=frame, track_id=track_id, x=x, y=y, w=w, h=h, score=score)


def test_find_hard_windows_expands_missing_detection_runs():
    detections = {1: [det(1)], 2: [det(2)], 6: [det(6)]}
    tracks = {1: [row(1)], 2: [row(2)], 6: [row(6)]}

    windows = find_hard_windows(
        detections,
        tracks,
        total_frames=6,
        cfg={
            "trigger_missing_run": 3,
            "window_pre_frames": 1,
            "window_post_frames": 1,
            "merge_gap_frames": 1,
            "trigger_id_switch_count": 2,
            "trigger_id_switch_window": 30,
        },
    )

    assert windows == [Sam3Window(start_frame=2, end_frame=6, reasons=("no_detection_run",))]


def test_find_hard_windows_ignores_id_switches_by_default():
    detections = {frame: [det(frame)] for frame in range(1, 6)}
    tracks = {
        1: [row(1, track_id=1)],
        2: [row(2, track_id=2)],
        3: [row(3, track_id=3)],
        4: [row(4, track_id=4)],
        5: [row(5, track_id=5)],
    }

    windows = find_hard_windows(
        detections,
        tracks,
        total_frames=5,
        cfg={
            "window_pre_frames": 1,
            "window_post_frames": 1,
            "merge_gap_frames": 1,
            "trigger_id_switch_count": 2,
            "trigger_id_switch_window": 30,
        },
    )

    assert windows == []


def test_find_hard_windows_can_trigger_on_id_switches_when_enabled():
    detections = {frame: [det(frame)] for frame in range(1, 6)}
    tracks = {
        1: [row(1, track_id=1)],
        2: [row(2, track_id=2)],
        3: [row(3, track_id=3)],
        4: [row(4, track_id=4)],
        5: [row(5, track_id=5)],
    }

    windows = find_hard_windows(
        detections,
        tracks,
        total_frames=5,
        cfg={
            "trigger_id_switch_enabled": True,
            "window_pre_frames": 0,
            "window_post_frames": 0,
            "merge_gap_frames": 1,
            "trigger_id_switch_count": 2,
            "trigger_id_switch_window": 30,
        },
    )

    assert windows == [Sam3Window(start_frame=2, end_frame=5, reasons=("id_switch",))]


def test_find_hard_windows_does_not_flag_constant_velocity_track():
    detections = {frame: [det(frame)] for frame in range(1, 8)}
    tracks = {frame: [row(frame, x=frame * 10.0)] for frame in range(1, 8)}

    result = find_hard_window_result(
        detections,
        tracks,
        total_frames=7,
        cfg={
            "trigger_motion_outlier_enabled": True,
            "trigger_box_outlier_enabled": False,
            "motion_min_history": 3,
            "motion_history_frames": 8,
            "motion_max_gap_frames": 5,
            "motion_min_error_px": 40,
            "motion_speed_multiplier": 4.0,
            "motion_box_diag_multiplier": 2.0,
            "window_pre_frames": 0,
            "window_post_frames": 0,
            "merge_gap_frames": 0,
        },
    )

    assert result.windows == []
    assert result.frame_reasons == {}


def test_find_hard_windows_flags_large_motion_jump():
    detections = {frame: [det(frame)] for frame in range(1, 6)}
    tracks = {
        1: [row(1, x=10.0)],
        2: [row(2, x=20.0)],
        3: [row(3, x=30.0)],
        4: [row(4, x=40.0)],
        5: [row(5, x=300.0)],
    }

    result = find_hard_window_result(
        detections,
        tracks,
        total_frames=5,
        cfg={
            "trigger_motion_outlier_enabled": True,
            "trigger_box_outlier_enabled": False,
            "motion_min_history": 3,
            "motion_history_frames": 8,
            "motion_max_gap_frames": 5,
            "motion_min_error_px": 40,
            "motion_speed_multiplier": 4.0,
            "motion_box_diag_multiplier": 2.0,
            "window_pre_frames": 0,
            "window_post_frames": 0,
            "merge_gap_frames": 0,
        },
    )

    assert result.windows == [Sam3Window(start_frame=5, end_frame=5, reasons=("motion_outlier",))]
    assert result.frame_reasons == {5: ("motion_outlier",)}


def test_find_hard_windows_flags_box_size_outlier():
    detections = {frame: [det(frame)] for frame in range(1, 6)}
    tracks = {
        1: [row(1, x=10.0, w=8.0, h=8.0)],
        2: [row(2, x=20.0, w=8.0, h=8.0)],
        3: [row(3, x=30.0, w=8.0, h=8.0)],
        4: [row(4, x=40.0, w=8.0, h=8.0)],
        5: [row(5, x=50.0, w=80.0, h=80.0)],
    }

    result = find_hard_window_result(
        detections,
        tracks,
        total_frames=5,
        cfg={
            "trigger_motion_outlier_enabled": False,
            "trigger_box_outlier_enabled": True,
            "motion_min_history": 3,
            "motion_history_frames": 8,
            "box_area_ratio_max": 5.0,
            "box_area_ratio_min": 0.2,
            "box_aspect_ratio_min": 0.25,
            "box_aspect_ratio_max": 4.0,
            "window_pre_frames": 0,
            "window_post_frames": 0,
            "merge_gap_frames": 0,
        },
    )

    assert result.windows == [Sam3Window(start_frame=5, end_frame=5, reasons=("box_outlier",))]
    assert result.frame_reasons == {5: ("box_outlier",)}


def test_fuse_tracks_prefers_sam3_inside_hard_windows_and_uses_single_id():
    tracks = {
        1: [row(1, track_id=5)],
        2: [row(2, track_id=6)],
        3: [row(3, track_id=7)],
    }
    sam3 = [
        Sam3Record(
            frame=2,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.9,
            x=30.0,
            y=40.0,
            w=5.0,
            h=5.0,
        )
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(2, 2, ("test",))],
        total_frames=3,
        frame_reasons={2: ("no_detection_run",)},
    )

    assert [item.track_id for item in fused] == [1, 1, 1]
    assert [(item.frame, item.x, item.y) for item in fused] == [(1, 10.0, 20.0), (2, 30.0, 40.0), (3, 10.0, 20.0)]


def test_fuse_tracks_keeps_baseline_on_context_frames_by_default():
    tracks = {
        1: [row(1, x=10.0)],
        2: [row(2, x=20.0)],
        3: [row(3, x=30.0)],
    }
    sam3 = [
        Sam3Record(
            frame=1,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.9,
            x=300.0,
            y=40.0,
            w=5.0,
            h=5.0,
        ),
        Sam3Record(
            frame=2,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.9,
            x=40.0,
            y=40.0,
            w=5.0,
            h=5.0,
        ),
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(1, 3, ("no_detection_run",))],
        total_frames=3,
        frame_reasons={2: ("no_detection_run",)},
    )

    assert [(item.frame, item.x) for item in fused] == [(1, 10.0), (2, 40.0), (3, 30.0)]


def test_fuse_tracks_can_still_use_window_wide_sam3_policy():
    tracks = {
        1: [row(1, x=10.0)],
        2: [row(2, x=20.0)],
    }
    sam3 = [
        Sam3Record(
            frame=1,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.9,
            x=300.0,
            y=40.0,
            w=5.0,
            h=5.0,
        )
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(1, 2, ("no_detection_run",))],
        total_frames=2,
        frame_reasons={2: ("no_detection_run",)},
        sam3_fusion_policy="window",
    )

    assert [(item.frame, item.x) for item in fused] == [(1, 300.0), (2, 20.0)]


def test_fuse_tracks_leaves_gap_for_suspicious_frame_without_sam3():
    tracks = {
        1: [row(1)],
        2: [row(2, x=300.0)],
        3: [row(3)],
    }

    fused = fuse_tracks(
        tracks,
        [],
        [Sam3Window(2, 2, ("motion_outlier",))],
        total_frames=3,
        frame_reasons={2: ("motion_outlier",)},
        suspicious_fallback_policy="gap",
    )

    assert [item.frame for item in fused] == [1, 3]


def test_fuse_tracks_uses_sam3_for_suspicious_frame_when_available():
    tracks = {
        1: [row(1)],
        2: [row(2, x=300.0)],
        3: [row(3)],
    }
    sam3 = [
        Sam3Record(
            frame=2,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.9,
            x=32.0,
            y=42.0,
            w=5.0,
            h=5.0,
        )
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(2, 2, ("motion_outlier",))],
        total_frames=3,
        frame_reasons={2: ("motion_outlier",)},
        suspicious_fallback_policy="gap",
    )

    assert [item.frame for item in fused] == [1, 2, 3]
    assert [(item.frame, item.x, item.y) for item in fused][1] == (2, 32.0, 42.0)


def test_fuse_tracks_leaves_gap_for_low_confidence_sam3():
    tracks = {
        1: [row(1)],
        2: [row(2, x=300.0)],
        3: [row(3)],
    }
    sam3 = [
        Sam3Record(
            frame=2,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.45,
            x=32.0,
            y=42.0,
            w=5.0,
            h=5.0,
        )
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(2, 2, ("no_detection_run",))],
        total_frames=3,
        frame_reasons={2: ("no_detection_run",)},
        suspicious_fallback_policy="gap",
        sam3_min_fusion_score=0.7,
    )

    assert [item.frame for item in fused] == [1, 3]


def test_fuse_tracks_accepts_high_confidence_sam3():
    tracks = {
        1: [row(1)],
        2: [row(2, x=300.0)],
        3: [row(3)],
    }
    sam3 = [
        Sam3Record(
            frame=2,
            detected=True,
            source_window=0,
            obj_id=0,
            score=0.85,
            x=32.0,
            y=42.0,
            w=5.0,
            h=5.0,
        )
    ]

    fused = fuse_tracks(
        tracks,
        sam3,
        [Sam3Window(2, 2, ("no_detection_run",))],
        total_frames=3,
        frame_reasons={2: ("no_detection_run",)},
        suspicious_fallback_policy="gap",
        sam3_min_fusion_score=0.7,
    )

    assert [(item.frame, item.x) for item in fused] == [(1, 10.0), (2, 32.0), (3, 10.0)]


def test_build_sam3_prompt_request_defaults_to_text_even_with_anchor():
    request = build_sam3_prompt_request(
        session_id="session",
        frame_index=0,
        output_prob_thresh=0.5,
        anchor_box=[0.1, 0.2, 0.01, 0.01],
        cfg={"prompt": "soccer ball"},
    )

    assert request["text"] == "soccer ball"
    assert "bounding_boxes" not in request


def test_build_sam3_prompt_request_can_use_anchor_in_auto_mode():
    request = build_sam3_prompt_request(
        session_id="session",
        frame_index=0,
        output_prob_thresh=0.5,
        anchor_box=[0.1, 0.2, 0.01, 0.01],
        cfg={"prompt_mode": "auto", "prompt": "soccer ball"},
    )

    assert request["bounding_boxes"] == [[0.1, 0.2, 0.01, 0.01]]
    assert request["bounding_box_labels"] == [1]
    assert "text" not in request


def test_outputs_to_candidates_converts_normalized_sam3_boxes():
    outputs = {
        "out_obj_ids": np.asarray([0]),
        "out_boxes_xywh": np.asarray([[0.5, 0.25, 0.1, 0.2]], dtype=np.float32),
        "out_probs": np.asarray([0.75], dtype=np.float32),
    }

    candidates = outputs_to_candidates(outputs, frame_width=1920, frame_height=1080, cfg={"min_area": 1, "max_area": 0})

    assert len(candidates) == 1
    assert candidates[0].x == pytest.approx(960.0)
    assert candidates[0].y == pytest.approx(270.0)
    assert candidates[0].w == pytest.approx(192.0)
    assert candidates[0].h == pytest.approx(216.0)


def test_config_validation_reports_missing_sam3_checkpoint(tmp_path: Path):
    yolo_path = tmp_path / "yolo26l.pt"
    yolo_path.write_bytes(b"placeholder")
    config = {
        "detector": {"model_path": str(yolo_path)},
        "sam3": {
            "enabled": True,
            "repo_path": "D:/Thesis/sam3",
            "checkpoint_path": str(tmp_path / "missing_sam3.pt"),
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="SAM3 checkpoint not found"):
        load_config(config_path)
