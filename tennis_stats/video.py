from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def find_video(directory: str | Path) -> Path:
    """Locate the downloaded video file (video.*) in a run directory.

    yt-dlp may write any container extension (mp4, webm, mkv) depending on the
    available streams, so we glob rather than assume .mp4.
    """
    matches = sorted(Path(directory).glob("video.*"))
    if not matches:
        raise FileNotFoundError(f"No video.* found in {directory}")
    return matches[0]


def probe_video(path: str | Path) -> dict:
    """Read fps, frame count, dimensions, and duration from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    duration_s = frame_count / fps if fps else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_s": duration_s,
    }


class VideoReader:
    """Iterate frames of a video sampled at an approximate target frame rate."""

    def __init__(self, path: str | Path, sample_fps: float = 1.0):
        if sample_fps <= 0:
            raise ValueError(f"sample_fps must be positive, got {sample_fps}")
        self.path = str(path)
        self.sample_fps = sample_fps

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / self.sample_fps)))
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    yield (idx / fps, frame)
                idx += 1
        finally:
            cap.release()


def frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute grayscale difference between two frames, normalized to [0, 1]."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(ga, gb)) / 255.0)
