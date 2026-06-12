import cv2
import numpy as np
from tennis_stats.stages.segment import segment_stage
from tennis_stats.io import RunDir


def _write_two_scene_video(path, fps=10):
    # Scene 1 (1s): strong court-like lines. Scene 2 (1s): blank. Hard cut between.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (200, 200))
    assert writer.isOpened(), "MJPG writer unavailable"
    court = np.zeros((200, 200, 3), dtype=np.uint8)
    for y in (40, 80, 120, 160):
        cv2.line(court, (10, y), (190, y), (255, 255, 255), 2)
    for x in (60, 140):
        cv2.line(court, (x, 10), (x, 190), (255, 255, 255), 2)
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    for _ in range(fps):
        writer.write(court)
    for _ in range(fps):
        writer.write(blank)
    writer.release()


def test_segment_stage_isolates_court_scene(tmp_path):
    run = RunDir("vid", base=tmp_path)
    _write_two_scene_video(run.path / "video.mp4")
    segment_stage(run, {"sample_fps": 5.0, "cut_threshold": 0.05, "court_score_threshold": 1.0})
    out = run.read_json("segments")["segments"]
    assert len(out) == 1                       # only the court scene survives
    assert out[0]["start_s"] < 0.5             # starts at the beginning
    assert out[0]["end_s"] > 0.5               # has real duration (not a degenerate t=0 blip)
    assert out[0]["end_s"] < 1.5               # ends around the cut (~1s), not into scene 2


def test_segment_stage_handles_unreadable_as_empty(tmp_path):
    run = RunDir("vid", base=tmp_path)
    # No frames written; an empty/short video yields no frames -> empty segments.
    cv2.VideoWriter(
        str(run.path / "video.mp4"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48)
    ).release()
    segment_stage(run, {})
    assert run.read_json("segments")["segments"] == []
