import cv2
import numpy as np
import pytest
from tennis_stats.video import find_video, probe_video, VideoReader, frame_diff


def test_find_video_locates_any_extension(tmp_path):
    (tmp_path / "video.webm").write_bytes(b"x")
    assert find_video(tmp_path).name == "video.webm"


def test_find_video_raises_when_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_video(tmp_path)


def _write_video(path, n_frames, fps=10, size=(64, 48), color_step=10):
    # AVI + MJPG is the most portable encoder across OpenCV builds.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened(), "MJPG/AVI writer unavailable in this OpenCV build"
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * color_step) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_probe_video_reports_dimensions_and_count(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n_frames=20, fps=10, size=(64, 48))
    meta = probe_video(p)
    assert meta["width"] == 64
    assert meta["height"] == 48
    assert meta["frame_count"] == 20
    assert meta["fps"] == pytest.approx(10, abs=1)
    assert meta["duration_s"] == pytest.approx(2.0, abs=0.3)


def test_video_reader_samples_at_target_rate(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, n_frames=20, fps=10)   # 2s of video
    reader = VideoReader(p, sample_fps=5.0)  # ~ every other frame -> ~10 samples
    samples = list(reader.frames())
    assert 8 <= len(samples) <= 12
    times = [t for t, _ in samples]
    assert times == sorted(times)
    assert times[0] == pytest.approx(0.0, abs=0.01)


def test_video_reader_empty_clip_yields_nothing(tmp_path):
    p = tmp_path / "empty.avi"
    _write_video(p, n_frames=0, fps=10)   # yt-dlp can produce a 0-frame partial file
    assert list(VideoReader(p).frames()) == []


def test_video_reader_rejects_nonpositive_sample_fps(tmp_path):
    with pytest.raises(ValueError):
        VideoReader(tmp_path / "v.avi", sample_fps=0)


def test_frame_diff_zero_for_identical_and_high_for_opposite():
    black = np.zeros((10, 10, 3), dtype=np.uint8)
    white = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert frame_diff(black, black) == pytest.approx(0.0)
    assert frame_diff(black, white) == pytest.approx(1.0, abs=0.01)
