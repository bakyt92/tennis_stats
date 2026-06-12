import cv2
import numpy as np


def court_line_score(frame: np.ndarray, min_line_frac: float = 0.3) -> float:
    """Count long straight lines in a frame as a coarse court-presence signal.

    Higher means more long straight lines (more likely a court main-camera view).
    Returns 0.0 when no qualifying lines are found.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    h, w = gray.shape
    min_len = int(min_line_frac * min(h, w))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=50, minLineLength=min_len, maxLineGap=10
    )
    return 0.0 if lines is None else float(len(lines))


def find_cuts(diffs: list[float], threshold: float) -> list[int]:
    """Indices i where diffs[i] >= threshold (a scene cut after sampled frame i)."""
    return [i for i, d in enumerate(diffs) if d >= threshold]


def shots_from_cuts(n_frames: int, cuts: list[int]) -> list[tuple[int, int]]:
    """Partition [0, n_frames) into (start, end) shots; end is exclusive.

    Each cut index c marks the last frame of a shot, so the next shot starts at c+1.
    Precondition: cut indices are within [0, n_frames - 1]. Duplicates are ignored.
    """
    shots: list[tuple[int, int]] = []
    start = 0
    for c in sorted(set(cuts)):
        shots.append((start, c + 1))
        start = c + 1
    if start < n_frames:
        shots.append((start, n_frames))
    return shots


def main_camera_segments(
    shots: list[tuple[int, int]],
    shot_scores: list[float],
    score_threshold: float,
) -> list[tuple[int, int]]:
    """Merge contiguous shots whose score >= threshold into (start, end) index ranges."""
    segments: list[tuple[int, int]] = []
    for (start, end), score in zip(shots, shot_scores, strict=True):
        if score < score_threshold:
            continue
        if segments and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end)
        else:
            segments.append((start, end))
    return segments
