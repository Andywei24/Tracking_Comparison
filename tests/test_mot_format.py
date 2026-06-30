import csv
from io import StringIO

import numpy as np

from src.pipeline import write_mot_row


class DummyTrack:
    track_id = 7
    last_tlwh = np.asarray([10.123, 20.456, 5.0, 6.0])
    score = 0.87654


def test_write_mot_row_formats_challenge_columns():
    buffer = StringIO()
    writer = csv.writer(buffer)

    write_mot_row(writer, 3, DummyTrack())

    assert buffer.getvalue().strip() == "3,7,10.12,20.46,5.00,6.00,0.8765,-1,-1,-1"
