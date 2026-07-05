from src.pipeline import load_detections_csv, load_mot_tracks


def test_load_detections_csv_round_trips_baseline_rows(tmp_path):
    path = tmp_path / "detections.csv"
    path.write_text(
        "frame,x1,y1,x2,y2,score,class_id,class_name\n"
        "2,10.50,20.25,14.50,24.25,0.8000,0,item\n",
        encoding="utf-8",
    )

    detections = load_detections_csv(path)

    assert sorted(detections) == [2]
    assert detections[2][0].x1 == 10.5
    assert detections[2][0].class_name == "item"


def test_load_mot_tracks_round_trips_baseline_rows(tmp_path):
    path = tmp_path / "tracks_mot.txt"
    path.write_text("3,7,10.00,20.00,8.00,9.00,0.7500,-1,-1,-1\n", encoding="utf-8")

    tracks = load_mot_tracks(path)

    assert sorted(tracks) == [3]
    assert tracks[3][0].track_id == 7
    assert tracks[3][0].w == 8.0
