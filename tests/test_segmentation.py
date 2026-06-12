import cv2
import numpy as np
from tennis_stats.segmentation import (
    court_line_score,
    find_cuts,
    shots_from_cuts,
    main_camera_segments,
)


def test_court_line_score_zero_for_blank_positive_for_lines():
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert court_line_score(blank) == 0.0

    lined = np.zeros((200, 200, 3), dtype=np.uint8)
    for y in (40, 80, 120, 160):
        cv2.line(lined, (10, y), (190, y), (255, 255, 255), 2)
    for x in (60, 140):
        cv2.line(lined, (x, 10), (x, 190), (255, 255, 255), 2)
    assert court_line_score(lined) > 0.0
    assert court_line_score(lined) > court_line_score(blank)


def test_find_cuts_flags_indices_over_threshold():
    assert find_cuts([0.1, 0.9, 0.1, 0.8], threshold=0.5) == [1, 3]
    assert find_cuts([0.1, 0.2], threshold=0.5) == []
    assert find_cuts([0.5], threshold=0.5) == [0]   # boundary is inclusive (>=)


def test_shots_from_cuts_partitions_frames():
    # cut at frame index 1 means that frame ends a shot (end is exclusive)
    assert shots_from_cuts(5, [1]) == [(0, 2), (2, 5)]
    assert shots_from_cuts(3, []) == [(0, 3)]
    assert shots_from_cuts(5, [1, 3]) == [(0, 2), (2, 4), (4, 5)]   # multiple cuts
    assert shots_from_cuts(5, [1, 1]) == [(0, 2), (2, 5)]           # duplicates ignored


def test_main_camera_segments_merges_contiguous_above_threshold():
    shots = [(0, 2), (2, 5), (5, 7)]
    scores = [5.0, 5.0, 0.0]          # first two are court, last is not
    assert main_camera_segments(shots, scores, score_threshold=3.0) == [(0, 5)]


def test_main_camera_segments_keeps_gaps_separate():
    shots = [(0, 2), (2, 4), (4, 6)]
    scores = [5.0, 0.0, 5.0]          # court, not, court -> two separate segments
    assert main_camera_segments(shots, scores, score_threshold=3.0) == [(0, 2), (4, 6)]
