from typing import Any

from tennis_stats import config
from tennis_stats.io import RunDir
from tennis_stats.segmentation import (
    court_line_score,
    find_cuts,
    main_camera_segments,
    shots_from_cuts,
)
from tennis_stats.video import VideoReader, find_video, frame_diff


def segment_stage(run: RunDir, params: dict[str, Any]) -> None:
    """Write main-camera play time-ranges to segments.json.

    Each segment's start_s/end_s are the timestamps of the first and last
    *sampled* frames, so end_s can trail the true cut by up to one sample
    interval. The court-presence signal is a coarse classical line count
    (see court_line_score) and will need calibration on real broadcast footage.
    """
    sample_fps = params.get("sample_fps", config.SEGMENT_SAMPLE_FPS)
    cut_threshold = params.get("cut_threshold", config.CUT_THRESHOLD)
    court_threshold = params.get("court_score_threshold", config.COURT_SCORE_THRESHOLD)

    # find_video raises if the download stage produced nothing — that aborts (boundary failure).
    reader = VideoReader(find_video(run.path), sample_fps=sample_fps)
    times: list[float] = []
    frames = []
    try:
        for t, frame in reader.frames():
            times.append(t)
            frames.append(frame)
    except FileNotFoundError:
        # find_video confirmed the file exists, so this is VideoReader's "cannot
        # open" signal for an empty/corrupt video — degrade to no segments.
        pass

    if len(frames) < 2:
        run.write_json("segments", {"segments": []})
        return

    diffs = [frame_diff(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    cuts = find_cuts(diffs, cut_threshold)
    shots = shots_from_cuts(len(frames), cuts)
    scores = [
        sum(court_line_score(frames[i]) for i in range(s, e)) / (e - s)
        for (s, e) in shots
    ]
    index_segments = main_camera_segments(shots, scores, court_threshold)
    segments = [{"start_s": times[s], "end_s": times[e - 1]} for (s, e) in index_segments]
    run.write_json("segments", {"segments": segments})
