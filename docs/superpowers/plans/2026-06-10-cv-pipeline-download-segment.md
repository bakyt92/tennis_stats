# CV Pipeline Download & Segment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first two real pipeline stages — `download` (YouTube → local video + `source.json`) and `segment` (isolate main-camera play time-ranges) — and evolve the orchestration engine to cascade cache invalidation and support `--force <stage>`.

**Architecture:** Builds on the Plan 1 foundation (`RunDir`, `stage_hash`, `run_pipeline`, `STAGES`). Stages now receive `(run, params)`. `download` wraps `yt-dlp` (dependency-injected for testing) and probes the file with OpenCV. `segment` samples frames, detects scene cuts via frame differencing, scores each shot for court-line presence with a classical Canny+Hough heuristic (no deep model — that arrives in Plan 3), and merges contiguous main-camera shots into segments. All heuristic thresholds live in `config.py`. Pure logic is split from I/O so it is unit-testable without video files.

**Tech Stack:** Python 3.11, OpenCV, NumPy, yt-dlp, Typer, pytest.

This is Plan 2 of 5 for the CV pipeline sub-project (see `docs/superpowers/specs/2026-06-09-tennis-cv-pipeline-design.md`). Plan 1 (foundation) is merged. Plans 3-5: court/players, ball/bounce, rally/export.

**Design note on the segment heuristic:** Per decision during planning, the V1 segment stage uses a *classical* court-presence signal (Canny edge + Hough line geometry), independent of the deep court-keypoint CNN built in Plan 3. This is a coarse "is the court roughly visible in a main-camera layout?" filter; the CNN later does precise homography. Thresholds are best-effort and tunable via `config.py`.

---

## File Structure

- Modify `tennis_stats/cli.py` — evolve `run_pipeline` (cascading cache + `force`), change `Stage` to `(run, params)`, swap `STAGES` to the real stages, extend `run-all`
- Modify `tennis_stats/config.py` — add segmentation tuning constants
- Modify `pyproject.toml` — add `yt-dlp` dependency
- Create `tennis_stats/video.py` — `probe_video`, `VideoReader`, `frame_diff` (OpenCV video I/O)
- Create `tennis_stats/segmentation.py` — pure segmentation logic: `court_line_score`, `find_cuts`, `shots_from_cuts`, `main_camera_segments`
- Create `tennis_stats/stages/__init__.py`
- Create `tennis_stats/stages/download.py` — `download_video` + `download_stage`
- Create `tennis_stats/stages/segment.py` — `segment_stage`
- Tests mirror each module under `tests/`

Pure logic (`segmentation.py`) is deliberately separate from the stage wrappers (`stages/*.py`) and video I/O (`video.py`) so the algorithmic core is testable without decoding video.

---

### Task 1: Evolve the orchestration engine (cascading cache + force)

**Files:**
- Modify: `tennis_stats/cli.py`
- Test: `tests/test_cli.py` (replace contents)

The engine must (a) pass `(run, params)` to each stage, (b) cascade invalidation — each stage's cache key includes the keys of all upstream stages, so changing an early stage re-runs everything after it, and (c) support `force="<stage>"` to re-run that stage and all subsequent ones.

- [ ] **Step 1: Replace `tests/test_cli.py` with the failing tests**

```python
# tests/test_cli.py
import pytest
from typer.testing import CliRunner
from tennis_stats.cli import app, run_pipeline

runner = CliRunner()


def _recording_stages(calls):
    return [
        ("a", lambda run, p: calls.append("a")),
        ("b", lambda run, p: calls.append("b")),
    ]


def test_all_stages_run_first_time_then_cached(tmp_path):
    calls = []
    run_pipeline("v", _recording_stages(calls), base=tmp_path)
    run_pipeline("v", _recording_stages(calls), base=tmp_path)
    assert calls == ["a", "b"]   # second run fully cached


def test_changing_upstream_param_reruns_downstream(tmp_path):
    calls = []
    run_pipeline("v", _recording_stages(calls), base=tmp_path, params={"a": {"x": 1}})
    run_pipeline("v", _recording_stages(calls), base=tmp_path, params={"a": {"x": 2}})
    assert calls == ["a", "b", "a", "b"]   # a changed -> a and b both rerun


def test_changing_downstream_param_reruns_only_it(tmp_path):
    calls = []
    run_pipeline("v", _recording_stages(calls), base=tmp_path, params={"b": {"y": 1}})
    run_pipeline("v", _recording_stages(calls), base=tmp_path, params={"b": {"y": 2}})
    assert calls == ["a", "b", "b"]   # only b reran; a stayed cached


def test_force_reruns_from_stage_onward(tmp_path):
    calls = []
    stages = [
        ("a", lambda run, p: calls.append("a")),
        ("b", lambda run, p: calls.append("b")),
        ("c", lambda run, p: calls.append("c")),
    ]
    run_pipeline("v", stages, base=tmp_path)
    run_pipeline("v", stages, base=tmp_path, force="b")
    assert calls == ["a", "b", "c", "b", "c"]   # a cached, b+c forced


def test_force_unknown_stage_raises(tmp_path):
    with pytest.raises(ValueError):
        run_pipeline("v", [("a", lambda run, p: None)], base=tmp_path, force="zzz")


def test_run_all_without_video_id_fails():
    result = runner.invoke(app, ["run-all"])
    assert result.exit_code != 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv/bin/activate && python -m pytest tests/test_cli.py -v`
Expected: FAIL — `run_pipeline()` rejects `params=`/`force=` (TypeError) and stages get one arg.

- [ ] **Step 3: Rewrite the engine in `tennis_stats/cli.py`**

Replace the entire file with:

```python
# tennis_stats/cli.py
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from tennis_stats.io import RunDir, stage_hash

Stage = tuple[str, Callable[[RunDir, dict[str, Any]], None]]

app = typer.Typer(help="Tennis stats CV pipeline")


@app.callback()
def _main() -> None:
    """Tennis stats CV pipeline."""


def _echo_stage(run: RunDir, params: dict[str, Any]) -> None:
    run.write_json("echo", {"video_id": run.video_id})


# (name, fn) in execution order. Real stages are wired in a later task.
STAGES: list[Stage] = [("echo", _echo_stage)]


def _forced_from(stages: list[Stage], force: str | None) -> set[str]:
    if force is None:
        return set()
    names = [n for n, _ in stages]
    if force not in names:
        raise ValueError(f"Unknown stage to force: {force!r}. Known stages: {names}")
    return set(names[names.index(force):])


def run_pipeline(
    video_id: str,
    stages: list[Stage],
    base: str | Path = "data/runs",
    params: dict[str, dict[str, Any]] | None = None,
    force: str | None = None,
) -> RunDir:
    params = params or {}
    forced = _forced_from(stages, force)
    run = RunDir(video_id, base=base)
    upstream: list[str] = []
    for name, fn in stages:
        # Cache key chains in all upstream hashes, so an upstream change cascades.
        h = stage_hash({"params": params.get(name, {}), "upstream": list(upstream)})
        if name in forced or run.should_run(name, h):
            fn(run, params.get(name, {}))
            run.record_stage(name, h)
        upstream.append(h)
    return run


@app.command("run-all")
def run_all(video_id: str, base: str = "data/runs") -> None:
    run_pipeline(video_id, STAGES, base=base)
    typer.echo(f"Pipeline complete for {video_id}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Run the full suite (no regressions)**

Run: `python -m pytest -q`
Expected: PASS (all)

- [ ] **Step 6: Commit**

```bash
git add tennis_stats/cli.py tests/test_cli.py
git commit -m "feat: cascade cache invalidation and add force to run_pipeline"
```

---

### Task 2: Video I/O helpers

**Files:**
- Create: `tennis_stats/video.py`
- Test: `tests/test_video.py`

`probe_video` reads metadata; `VideoReader.frames()` yields `(timestamp_s, frame)` sampled at a target rate; `frame_diff` is a normalized grayscale difference in [0, 1].

- [ ] **Step 1: Write the failing test**

```python
# tests/test_video.py
import cv2
import numpy as np
import pytest
from tennis_stats.video import probe_video, VideoReader, frame_diff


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


def test_frame_diff_zero_for_identical_and_high_for_opposite():
    black = np.zeros((10, 10, 3), dtype=np.uint8)
    white = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert frame_diff(black, black) == pytest.approx(0.0)
    assert frame_diff(black, white) == pytest.approx(1.0, abs=0.01)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_video.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.video'`

- [ ] **Step 3: Write the implementation**

```python
# tennis_stats/video.py
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def probe_video(path: str | Path) -> dict:
    """Read fps, frame count, dimensions, and duration from a video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_video.py -v`
Expected: PASS (3 tests). If the MJPG writer is unavailable the first two tests assert-fail with a clear message — on a normal OpenCV build it is present.

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/video.py tests/test_video.py
git commit -m "feat: add video probe, sampling reader, and frame diff"
```

---

### Task 3: Pure segmentation logic

**Files:**
- Create: `tennis_stats/segmentation.py`
- Test: `tests/test_segmentation.py`

Four functions: `court_line_score` (Canny+Hough line count for a frame), `find_cuts` (scene-cut indices from a diff sequence), `shots_from_cuts` (partition frame indices into shots), `main_camera_segments` (merge contiguous above-threshold shots into index ranges).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_segmentation.py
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


def test_shots_from_cuts_partitions_frames():
    # cut at frame index 1 means that frame ends a shot (end is exclusive)
    assert shots_from_cuts(5, [1]) == [(0, 2), (2, 5)]
    assert shots_from_cuts(3, []) == [(0, 3)]


def test_main_camera_segments_merges_contiguous_above_threshold():
    shots = [(0, 2), (2, 5), (5, 7)]
    scores = [5.0, 5.0, 0.0]          # first two are court, last is not
    assert main_camera_segments(shots, scores, score_threshold=3.0) == [(0, 5)]


def test_main_camera_segments_keeps_gaps_separate():
    shots = [(0, 2), (2, 4), (4, 6)]
    scores = [5.0, 0.0, 5.0]          # court, not, court -> two separate segments
    assert main_camera_segments(shots, scores, score_threshold=3.0) == [(0, 2), (4, 6)]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_segmentation.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.segmentation'`

- [ ] **Step 3: Write the implementation**

```python
# tennis_stats/segmentation.py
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
    """
    shots: list[tuple[int, int]] = []
    start = 0
    for c in sorted(cuts):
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
    for (start, end), score in zip(shots, shot_scores):
        if score < score_threshold:
            continue
        if segments and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end)
        else:
            segments.append((start, end))
    return segments
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_segmentation.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/segmentation.py tests/test_segmentation.py
git commit -m "feat: add pure segmentation logic (cuts, shots, court score)"
```

---

### Task 4: Download stage

**Files:**
- Modify: `pyproject.toml` (add `yt-dlp` dependency)
- Create: `tennis_stats/stages/__init__.py`
- Create: `tennis_stats/stages/download.py`
- Test: `tests/test_download.py`

`download_video` wraps `yt-dlp` with a dependency-injected factory so tests never hit the network. `download_stage` downloads, probes the file, and writes `source.json`.

- [ ] **Step 1: Add the dependency**

Edit `pyproject.toml` `dependencies` list to add `"yt-dlp>=2024.0"`. Then:

Run: `source .venv/bin/activate && pip install -e ".[dev]"`
Expected: installs yt-dlp.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_download.py
import cv2
import numpy as np
import pytest
from tennis_stats.stages.download import download_stage
from tennis_stats.io import RunDir


def _fake_ydl_factory(out_dir):
    """Returns a yt-dlp-like context manager that 'downloads' a tiny real video."""
    class _FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            path = out_dir / "video.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48)
            )
            assert writer.isOpened(), "mp4v writer unavailable"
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
    assert (run.path / "video.mp4").exists()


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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_download.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.stages'`

- [ ] **Step 4: Write the implementation**

```python
# tennis_stats/stages/__init__.py
```

```python
# tennis_stats/stages/download.py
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
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_download.py -v`
Expected: PASS (2 tests). (If the `mp4v` writer is unavailable the first test assert-fails clearly; it is present on standard macOS/Linux OpenCV builds.)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml tennis_stats/stages/__init__.py tennis_stats/stages/download.py tests/test_download.py
git commit -m "feat: add download stage wrapping yt-dlp"
```

---

### Task 5: Segment stage

**Files:**
- Create: `tennis_stats/stages/segment.py`
- Test: `tests/test_segment.py`

`segment_stage` locates the downloaded video, samples frames, computes per-frame diffs and court scores, detects cuts, builds shots, scores each shot (mean court score), merges main-camera shots, and writes `segments.json` as a list of `{start_s, end_s}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_segment.py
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
    segment_stage(run, {"sample_fps": 5.0, "cut_threshold": 0.1, "court_score_threshold": 1.0})
    out = run.read_json("segments")["segments"]
    assert len(out) == 1                       # only the court scene survives
    assert out[0]["start_s"] < 0.5             # starts at the beginning
    assert out[0]["end_s"] < 1.5               # ends around the cut (~1s), not into scene 2


def test_segment_stage_handles_unreadable_as_empty(tmp_path):
    run = RunDir("vid", base=tmp_path)
    # No video written; an empty/short video yields no frames -> empty segments.
    cv2.VideoWriter(
        str(run.path / "video.mp4"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48)
    ).release()
    segment_stage(run, {})
    assert run.read_json("segments")["segments"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_segment.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.stages.segment'`

- [ ] **Step 3: Write the implementation**

```python
# tennis_stats/stages/segment.py
from typing import Any

from tennis_stats import config
from tennis_stats.io import RunDir
from tennis_stats.segmentation import (
    court_line_score,
    find_cuts,
    main_camera_segments,
    shots_from_cuts,
)
from tennis_stats.video import VideoReader, frame_diff


def _find_video(run: RunDir):
    matches = sorted(run.path.glob("video.*"))
    if not matches:
        raise FileNotFoundError(f"No video.* found in {run.path}")
    return matches[0]


def segment_stage(run: RunDir, params: dict[str, Any]) -> None:
    sample_fps = params.get("sample_fps", config.SEGMENT_SAMPLE_FPS)
    cut_threshold = params.get("cut_threshold", config.CUT_THRESHOLD)
    court_threshold = params.get("court_score_threshold", config.COURT_SCORE_THRESHOLD)

    reader = VideoReader(_find_video(run), sample_fps=sample_fps)
    times: list[float] = []
    frames = []
    for t, frame in reader.frames():
        times.append(t)
        frames.append(frame)

    if len(frames) < 2:
        run.write_json("segments", {"segments": []})
        return

    diffs = [frame_diff(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    cuts = find_cuts(diffs, cut_threshold)
    shots = shots_from_cuts(len(frames), cuts)
    scores = [
        float(sum(court_line_score(frames[i]) for i in range(s, e)) / (e - s))
        for (s, e) in shots
    ]
    index_segments = main_camera_segments(shots, scores, court_threshold)
    segments = [{"start_s": times[s], "end_s": times[e - 1]} for (s, e) in index_segments]
    run.write_json("segments", {"segments": segments})
```

- [ ] **Step 4: Add the tuning constants to `tennis_stats/config.py`**

Append:

```python
# Segmentation tuning (stage 2).
SEGMENT_SAMPLE_FPS = 1.0
CUT_THRESHOLD = 0.3
COURT_SCORE_THRESHOLD = 3.0
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_segment.py -v`
Expected: PASS (2 tests)

- [ ] **Step 6: Commit**

```bash
git add tennis_stats/stages/segment.py tennis_stats/config.py tests/test_segment.py
git commit -m "feat: add segment stage isolating main-camera play"
```

---

### Task 6: Wire the real stages into the CLI

**Files:**
- Modify: `tennis_stats/cli.py`
- Test: `tests/test_cli.py` (add wiring tests; remove the obsolete echo stage)

Replace the placeholder `echo` stage with `download` then `segment`, and extend `run-all` to accept the YouTube `url` and a `--force` option, passing params from `config`.

- [ ] **Step 1: Add the wiring tests to `tests/test_cli.py`**

Append these tests (keep the engine tests from Task 1; the `_echo_stage` is being removed so no test should reference it):

```python
def test_run_all_invokes_pipeline_with_url(tmp_path, monkeypatch):
    import tennis_stats.cli as cli

    seen = {}

    def fake_download(run, params):
        seen["url"] = params["url"]
        run.write_json("source", {"youtube_id": "x"})

    def fake_segment(run, params):
        run.write_json("segments", {"segments": []})

    monkeypatch.setattr(cli, "STAGES", [("download", fake_download), ("segment", fake_segment)])
    result = runner.invoke(
        app, ["run-all", "vid", "https://youtu.be/x", "--base", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert seen["url"] == "https://youtu.be/x"


def test_run_all_passes_force(tmp_path, monkeypatch):
    import tennis_stats.cli as cli

    calls = []
    monkeypatch.setattr(
        cli,
        "STAGES",
        [("download", lambda r, p: calls.append("d")), ("segment", lambda r, p: calls.append("s"))],
    )
    args = ["run-all", "vid", "u", "--base", str(tmp_path)]
    runner.invoke(app, args)
    runner.invoke(app, args + ["--force", "segment"])
    assert calls == ["d", "s", "s"]   # second invocation forces only segment
```

- [ ] **Step 2: Run tests to verify the new ones fail**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL — `run-all` does not accept a `url` argument or `--force`.

- [ ] **Step 3: Update `tennis_stats/cli.py`**

Remove `_echo_stage`, import the real stages, replace `STAGES`, and rewrite `run_all`. Replace the `_echo_stage` + `STAGES` + `run_all` region with:

```python
from tennis_stats import config
from tennis_stats.stages.download import download_stage
from tennis_stats.stages.segment import segment_stage

# (name, fn) in execution order. Later plans append court/players/ball/etc.
STAGES: list[Stage] = [
    ("download", download_stage),
    ("segment", segment_stage),
]


@app.command("run-all")
def run_all(
    video_id: str,
    url: str,
    base: str = "data/runs",
    force: str | None = None,
) -> None:
    params = {
        "download": {"url": url},
        "segment": {
            "sample_fps": config.SEGMENT_SAMPLE_FPS,
            "cut_threshold": config.CUT_THRESHOLD,
            "court_score_threshold": config.COURT_SCORE_THRESHOLD,
        },
    }
    run_pipeline(video_id, STAGES, base=base, params=params, force=force)
    typer.echo(f"Pipeline complete for {video_id}")
```

Leave the top-of-file imports, `Stage`, `app`, `_main`, `_forced_from`, and `run_pipeline` unchanged from Task 1.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Run the full suite**

Run: `python -m pytest -q`
Expected: PASS (all tests across all plans)

- [ ] **Step 6: Commit**

```bash
git add tennis_stats/cli.py tests/test_cli.py
git commit -m "feat: wire download and segment stages into run-all"
```

---

## Self-Review

**Spec coverage (download + segment portions of the design):**
- Download via `yt-dlp` → local video + metadata (`source.json`) → Task 4.
- Main-camera play segmentation, skipping cutaways → Tasks 3 + 5 (classical court-presence + scene-cut, per the planning decision).
- `segments.json` time-range artifact → Task 5.
- Graceful degradation (unreadable/short video → empty segments, no crash) → Task 5 second test.
- Cascading cache invalidation + `--force <stage>` (carry-forward from Plan 1 final review, due now that two real stages chain) → Task 1.
- Stage signature evolves to `(run, params)` (carry-forward decision point) → Task 1.

**Placeholder scan:** No TBD/TODO. Every code step has runnable code; every test step has concrete assertions and expected output. Heuristic thresholds are concrete values in `config.py`.

**Type consistency:** `Stage = tuple[str, Callable[[RunDir, dict], None]]`; `run_pipeline(video_id, stages, base, params, force)`; stages called as `fn(run, params)`; `download_stage(run, params, ydl_factory=...)`; `segment_stage(run, params)`; `probe_video(path) -> dict` with keys `fps/frame_count/width/height/duration_s`; `VideoReader(path, sample_fps).frames() -> (t, frame)`; `court_line_score(frame) -> float`; `find_cuts(diffs, threshold) -> list[int]`; `shots_from_cuts(n, cuts) -> list[tuple]`; `main_camera_segments(shots, scores, score_threshold) -> list[tuple]`. All consistent across tasks.

**Known limitation carried forward:** `segments.json` is not yet validated by a schema, and `source.json` is a superset of `MATCH_SCHEMA.source`. The export stage (Plan 5) assembles and validates the final `match.json`; intermediate artifacts stay unvalidated by design.
