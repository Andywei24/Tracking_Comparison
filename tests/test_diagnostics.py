from scripts.analyze_tracking_gaps import compact_runs, parse_frame_spec


def test_parse_frame_spec_accepts_ranges_and_single_frames():
    assert parse_frame_spec("3,5-7,10") == [3, 5, 6, 7, 10]


def test_compact_runs_groups_contiguous_frames():
    assert compact_runs([1, 2, 3, 8, 10, 11]) == "1-3, 8, 10-11"
