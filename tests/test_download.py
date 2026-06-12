import cv2
import numpy as np
import pytest
from tennis_stats.stages.download import download_stage
from tennis_stats.io import RunDir


def _fake_ydl_factory(out_dir, ext="mp4", fourcc="mp4v"):
    """Returns a yt-dlp-like context manager that 'downloads' a tiny real video.

    The container extension is configurable to mimic yt-dlp producing non-mp4
    output (webm/mkv) when no pre-merged mp4 stream is available.
    """
    class _FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            path = out_dir / f"video.{ext}"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*fourcc), 10, (64, 48)
            )
            assert writer.isOpened(), f"{fourcc} writer unavailable"
            for i in range(10):
                writer.write(np.full((48, 64, 3), i * 20 % 256, dtype=np.uint8))
            writer.release()
            return {"id": "abc123", "title": "t"}

    return _FakeYDL


def test_download_stage_writes_source_metadata(tmp_path):
    run = RunDir("vid", base=tmp_path)
    download_stage(
        run,
        {"url": "https://youtu.be/abc123"},
        ydl_factory=_fake_ydl_factory(run.path),
    )
    source = run.read_json("source")
    assert source["youtube_id"] == "abc123"
    assert source["url"] == "https://youtu.be/abc123"
    assert source["width"] == 64
    assert source["height"] == 48
    assert source["fps"] == pytest.approx(10, abs=1)
    assert source["duration_s"] == pytest.approx(1.0, abs=0.3)   # 10 frames @ 10 fps
    assert (run.path / "video.mp4").exists()


def test_download_stage_handles_non_mp4_output(tmp_path):
    # yt-dlp can produce a non-mp4 container; the stage must still find & probe it.
    run = RunDir("vid", base=tmp_path)
    download_stage(
        run,
        {"url": "u"},
        ydl_factory=_fake_ydl_factory(run.path, ext="avi", fourcc="MJPG"),
    )
    source = run.read_json("source")
    assert source["width"] == 64
    assert source["height"] == 48
    assert (run.path / "video.avi").exists()


def test_download_stage_propagates_download_errors(tmp_path):
    run = RunDir("vid", base=tmp_path)

    class _BoomYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            raise RuntimeError("video unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        download_stage(run, {"url": "u"}, ydl_factory=lambda opts: _BoomYDL(opts))
