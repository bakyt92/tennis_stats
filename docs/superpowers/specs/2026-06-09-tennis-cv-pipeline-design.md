# Tennis Stats — CV Pipeline Design

**Date:** 2026-06-09
**Status:** Approved (design)
**Sub-project:** 1 of 3 (CV pipeline)

## Overview

`tennis_stats` analyzes tennis match videos from YouTube links and produces
structured match data plus visualizations. The product splits into three
independent sub-projects, each with its own spec → plan → build cycle:

1. **CV pipeline** — video → structured match data. *(this spec)*
2. **Data contract** — the `match.json` the pipeline emits and the web app
   consumes. Defined here as part of sub-project 1.
3. **Web visualization app** — data → interactive charts. Built last, against a
   stable `match.json`.

This spec covers sub-project 1 only.

### Goals

From a YouTube tennis video, produce all four of:

- **Ball trajectory & speed** (speed reported as an estimate — see Limitations).
- **Player movement / positioning** (court-coverage heatmaps, trails).
- **Ball bounce map** (top-down bounce locations, in/out).
- **Rally / shot stats** (rally length, shot counts, serve placement).

### Decisions

- **Footage:** "mixed / varies." The pipeline isolates and analyzes the
  **main-camera play segments** and skips replays, crowd, ads, and close-ups. A
  fixed-camera amateur video is simply "all main camera."
- **Models:** leverage existing OSS models; do not train/label our own for V1.
- **Compute:** offline batch on a **cloud GPU** (Colab / RunPod / container).
- **Architecture:** modular staged pipeline with `make`-style cached artifacts.

### Limitations (explicit)

- **Ball speed is approximate.** A single-camera homography maps the ground
  plane; an airborne ball sits above it, so projected mid-air speed is an
  estimate. Bounce-to-bounce ground distances are reliable. V1 labels speed as
  an estimate (`speed_kmh_est`).
- **Mixed-footage generality is best-effort.** Unusual broadcasts or heavy
  zoom/pan may yield partial coverage. The pipeline degrades gracefully (skips
  bad segments, records `warnings[]`) rather than failing.

## Architecture

Eight stages. Each stage consumes the previous stage's artifact and writes its
own, so any stage can be re-run from cache without redoing upstream work.

```
download → segment → court → players → ball → bounce → rally → export
```

| # | Stage | Responsibility | OSS / method | Output artifact |
|---|-------|----------------|--------------|-----------------|
| 1 | download | Fetch YouTube video at a fixed resolution (e.g. 720p) | `yt-dlp` | `video.mp4`, `meta.json` (fps, res, duration) |
| 2 | segment | Find main-camera play segments; drop cutaways | court-detector confidence on sampled frames + scene-cut detection | `segments.json` (time ranges) |
| 3 | court | Detect court keypoints → homography (pixels → court meters) | TennisCourtDetector CNN, or line-detect + RANSAC | `court.json` (homography per segment) |
| 4 | players | Detect & track the two players; project feet → court coords | YOLOv8 person + ByteTrack, court-region filter | `players.json` (per-frame court positions) |
| 5 | ball | Track the ball frame-by-frame | TrackNet (heatmap CNN) | `ball.json` (per-frame image xy + confidence) |
| 6 | bounce | Detect bounce events; project to court; in/out | trajectory apex/reversal heuristic + homography | `bounces.json` (court xy, in/out) |
| 7 | rally | Segment rallies & shots; serve detection; shot direction | ball trajectory + bounces + player-contact logic | `rallies.json` |
| 8 | export | Merge all into the data contract + aggregate stats | pure assembly | `match.json` |

### Data flow notes

- Flow is linear; each arrow is a cached file.
- Stages 4 (players) and 5 (ball) are independent of each other and may run in
  parallel; both depend on stage 3 (court).
- Stage 2 reuses the court detector from stage 3 as its "is this the main
  camera?" signal — one model, two jobs.

## Components

Part A is pure Python.

- **Runtime:** Python 3.11, PyTorch (GPU) for TrackNet + YOLO.
- **Models:** `ultralytics` (YOLOv8) + ByteTrack; TrackNet weights;
  court-keypoint CNN.
- **Video/CV:** OpenCV, `yt-dlp`, optional PySceneDetect.
- **Data:** numpy, pandas. Artifacts as JSON (event/small data) + `.npz` (dense
  per-frame arrays).
- **CLI:** Typer — one command per stage plus `run-all`.
- **Packaging:** `pyproject.toml`; runs in a Colab notebook or CUDA container.

### Project structure

```
tennis_stats/
  pyproject.toml
  tennis_stats/
    cli.py            # Typer entrypoints, stage orchestration
    config.py         # court dimensions, thresholds, model paths
    geometry.py       # homography, ground-plane projection, in/out, court model
    io.py             # artifact read/write, caching, run manifest
    models/           # thin wrappers: tracknet.py, yolo.py, court_detector.py
    stages/
      download.py  segment.py  court.py  players.py
      ball.py  bounce.py  rally.py  export.py
  data/runs/<video_id>/   # cached per-stage artifacts + manifest.json
  tests/
```

### Caching / run model

- Each run is keyed by `<video_id>` under `data/runs/<video_id>/`.
- `manifest.json` records, per stage: completed?, artifact path, and a hash of
  (stage inputs + params + code version).
- A stage is skipped if its input hash is unchanged (`make`-style). Tweaking the
  bounce heuristic re-runs only stages 6→8, never the expensive ball tracking in
  stage 5.
- `--force <stage>` re-runs from that stage onward. `run-all` runs the full
  chain respecting the cache.
- Pay for ball tracking once per video; amortize across analytics iterations.

## Data contract: `match.json`

The interface between the pipeline and the future web app — the most important
artifact to keep stable. All spatial values are in **court meters** on a
standard tennis court (origin at center; x = sideline direction; y = baseline
direction), so the web app never needs the video or homography to draw a
top-down court.

```jsonc
{
  "schema_version": "1.0",
  "source": { "youtube_id": "...", "url": "...", "fps": 30, "duration_s": 5400 },
  "court": {
    "dimensions_m": { "length": 23.77, "singles_width": 8.23, "doubles_width": 10.97 },
    "segments": [ { "start_s": 12.4, "end_s": 95.0, "homography": [[/* 3x3 */]] } ]
  },
  "players": [
    {
      "track_id": 1, "label": "near",
      "positions": [ { "t": 12.4, "x": -1.2, "y": -11.0 } ]
    }
  ],
  "rallies": [
    {
      "id": 7, "start_s": 40.1, "end_s": 48.6, "shot_count": 5, "server": "near",
      "shots": [
        {
          "i": 0, "type": "serve", "hitter": "near", "contact_t": 40.1,
          "ball_track": [ { "t": 40.1, "x": -3.1, "y": -11.2 } ],
          "speed_kmh_est": 178,
          "bounce": { "t": 40.6, "x": 2.9, "y": 6.4, "in": true }
        }
      ]
    }
  ],
  "aggregates": {
    "bounce_map": [ { "x": 2.9, "y": 6.4, "in": true } ],
    "player_coverage": { "near": [], "far": [] },
    "rally_length_hist": { "1-3": 12, "4-6": 8, "7+": 3 },
    "serve_placement": { "near": { "deuce_wide": 4, "deuce_t": 2 } }
  },
  "warnings": [ "segment 3 (210-240s): low court-detection confidence, skipped" ]
}
```

Decisions baked in:

- **Both raw and aggregated data.** Raw (`rallies`, `players.positions`) lets
  the web app build anything; `aggregates` is precomputed for the four named
  analytics so the frontend stays simple.
- **Court meters everywhere**, never pixels.
- **`speed_kmh_est`** carries the "estimate" honesty in its name.
- **`warnings[]`** surfaces graceful degradation instead of silent gaps.
- **`schema_version`** guards the web app against breaking changes.

## Error handling

Fail loud at boundaries; degrade gracefully inside the pipeline.

| Situation | Behavior |
|-----------|----------|
| Download fails (private/geo-blocked/removed) | Abort with a clear message |
| No court detected anywhere | Warn "not a tennis main-camera video?", emit minimal `match.json` with `warnings`, exit non-zero |
| One segment has low court confidence | Skip segment, record in `warnings[]`, continue |
| Ball-tracking gaps | Interpolate short gaps (≤ N frames); leave long gaps untracked; downstream tolerates missing points |
| Player not detected in a frame | Position omitted for that timestamp, not zero-filled |
| Stage input artifact missing/wrong schema | Hard error before doing work; names which earlier stage to re-run |

Principle: boundary failures (bad input, can't download) abort; in-pipeline
imperfections (one bad segment, a tracking gap) degrade and get recorded in
`warnings[]`. No silent data loss.

## Testing

TDD on the pure logic; fixtures for the model-heavy parts.

- **Unit tests (pure, fast, CPU, test-first):**
  - `geometry`: pixel→court projection round-trips; in/out classification;
    homography from known keypoints.
  - `bounce`: detection on hand-crafted synthetic trajectories (known apexes).
  - `rally`: segmentation on synthetic ball + contact event sequences.
  - `export`: assembles a valid `match.json` from fixture stage artifacts.
- **Schema-contract test:** validate `match.json` against a JSON Schema — the
  guardrail protecting the future web app.
- **Golden test:** a short (~15s) clip (or tiny synthetic video) run end-to-end;
  assert schema validity + sane value ranges (positions on court, plausible
  speeds).
- **Model wrappers** (TrackNet / YOLO / court) tested against recorded model
  outputs so the suite stays fast and GPU-free in CI; heavy inference is
  exercised manually on the cloud GPU.

Rationale: model accuracy can't be meaningfully unit-tested in CI, so TDD
focuses on the geometry/bounce/rally/export logic where bugs are subtle and
cheap to catch.

## Out of scope (V1)

- Training or fine-tuning custom models.
- Real-time / live processing (offline batch only).
- Multi-user submission service / job queue (possible later layer).
- The web visualization app (sub-project 3).
