from src.trackers.deep_eiou import Deep_EIoU


def test_deep_eiou_accepts_yaml_style_tracker_config():
    tracker = Deep_EIoU(
        {
            "TRACK_HIGH_THRESH": 0.2,
            "TRACK_LOW_THRESH": 0.02,
            "NEW_TRACK_THRESH": 0.2,
            "TRACK_BUFFER": 60,
            "MATCH_THRESH": 0.8,
            "PROXIMITY_THRESH": 0.5,
            "APPEARANCE_THRESH": 0.25,
            "WITH_REID": True,
        },
        frame_rate=25,
    )

    assert tracker.args.with_reid is True
    assert tracker.args.match_thresh == 0.8
    assert tracker.track_high_thresh == 0.2
