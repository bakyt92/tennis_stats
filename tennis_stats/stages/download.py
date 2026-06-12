from collections.abc import Callable
from pathlib import Path
from typing import Any

import yt_dlp

from tennis_stats.io import RunDir
from tennis_stats.video import probe_video


def download_video(url: str, out_dir: str | Path, ydl_factory: Callable = yt_dlp.YoutubeDL) -> dict:
    """Download a video to out_dir/video.mp4. Returns yt-dlp's info dict."""
    out_dir = Path(out_dir)
    opts = {
        "format": "best[height<=720][ext=mp4]/best[height<=720]/best",
        "outtmpl": str(out_dir / "video.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
    }
    with ydl_factory(opts) as ydl:
        return ydl.extract_info(url, download=True)


def download_stage(
    run: RunDir,
    params: dict[str, Any],
    ydl_factory: Callable = yt_dlp.YoutubeDL,
) -> None:
    url = params["url"]
    info = download_video(url, run.path, ydl_factory=ydl_factory)
    probe = probe_video(run.path / "video.mp4")
    run.write_json(
        "source",
        {
            "youtube_id": info.get("id", ""),
            "url": url,
            "fps": probe["fps"],
            "duration_s": probe["duration_s"],
            "width": probe["width"],
            "height": probe["height"],
        },
    )
