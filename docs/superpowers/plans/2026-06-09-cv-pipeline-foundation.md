# CV Pipeline Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the pure-Python foundation of the tennis CV pipeline — project scaffold, court geometry, the cached-artifact run system, the `match.json` data contract, and a CLI stage-orchestration skeleton — with no GPU or external models required.

**Architecture:** A Typer CLI orchestrates a chain of stages. Each stage reads/writes a JSON artifact under `data/runs/<video_id>/` and is skipped when its input hash is unchanged (`make`-style caching via a run manifest). All spatial math lives in a pure `geometry` module operating in court meters. The final `match.json` is validated against a JSON Schema — the contract the future web app consumes.

**Tech Stack:** Python 3.11, OpenCV (`opencv-python-headless`), NumPy, Typer, `jsonschema`, pytest.

This is Plan 1 of 5 for the CV pipeline sub-project (see `docs/superpowers/specs/2026-06-09-tennis-cv-pipeline-design.md`). Later plans add download/segment, court/players, ball/bounce, and rally/export stages.

---

## File Structure

- `pyproject.toml` — package metadata, deps, pytest config
- `tennis_stats/__init__.py` — package marker, version
- `tennis_stats/config.py` — court dimensions + default thresholds
- `tennis_stats/geometry.py` — homography apply, pixel→court projection, court-region (in/out) classification
- `tennis_stats/io.py` — run directory, JSON artifact read/write, run manifest + stage caching
- `tennis_stats/schema.py` — `match.json` JSON Schema + validation helper
- `tennis_stats/cli.py` — Typer app, stage registry, `run-all` / per-stage commands
- `tests/` — one test module per source module

Each source file has a single responsibility; tests mirror the layout.

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `tennis_stats/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_smoke.py
import tennis_stats


def test_package_has_version():
    assert isinstance(tennis_stats.__version__, str)
    assert tennis_stats.__version__
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats'`

- [ ] **Step 3: Create the package and config**

```toml
# pyproject.toml
[project]
name = "tennis-stats"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "opencv-python-headless>=4.9",
    "typer>=0.12",
    "jsonschema>=4.21",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[project.scripts]
tennis-stats = "tennis_stats.cli:app"

[tool.pytest.ini_options]
testpaths = ["tests"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
```

```python
# tennis_stats/__init__.py
__version__ = "0.1.0"
```

```python
# tests/__init__.py
```

- [ ] **Step 4: Install and run the test**

Run: `pip install -e ".[dev]" && python -m pytest tests/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml tennis_stats/__init__.py tests/__init__.py tests/test_smoke.py
git commit -m "chore: scaffold tennis_stats package"
```

---

### Task 2: Court model & dimensions

**Files:**
- Create: `tennis_stats/config.py`
- Test: `tests/test_config.py`

The court coordinate frame: origin at court center, units in meters. `x` runs sideline-to-sideline, `y` runs baseline-to-baseline. Standard dimensions: length 23.77 m, doubles width 10.97 m, singles width 8.23 m, service line 6.40 m from the net.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from tennis_stats.config import COURT


def test_court_half_extents():
    assert COURT.half_length == 11.885          # 23.77 / 2
    assert round(COURT.singles_half_width, 3) == 4.115   # 8.23 / 2
    assert round(COURT.doubles_half_width, 3) == 5.485   # 10.97 / 2
    assert COURT.service_line_from_net == 6.40
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.config'`

- [ ] **Step 3: Write minimal implementation**

```python
# tennis_stats/config.py
from dataclasses import dataclass


@dataclass(frozen=True)
class CourtModel:
    length: float = 23.77
    singles_width: float = 8.23
    doubles_width: float = 10.97
    service_line_from_net: float = 6.40

    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def singles_half_width(self) -> float:
        return self.singles_width / 2

    @property
    def doubles_half_width(self) -> float:
        return self.doubles_width / 2


COURT = CourtModel()

# Default tuning thresholds (used by later stages).
BALL_GAP_INTERP_FRAMES = 5
COURT_CONFIDENCE_MIN = 0.5
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/config.py tests/test_config.py
git commit -m "feat: add court model and dimensions"
```

---

### Task 3: Homography projection

**Files:**
- Create: `tennis_stats/geometry.py`
- Test: `tests/test_geometry_projection.py`

`project_point` applies a 3x3 homography to a single (x, y) point via `cv2.perspectiveTransform`. A round-trip (court → image → court) must recover the original point.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_geometry_projection.py
import numpy as np
import cv2
from tennis_stats.geometry import project_point


def _homographies():
    # Court doubles corners (meters) -> a trapezoid in image pixels.
    court = np.array([[-5.485, -11.885], [5.485, -11.885],
                      [5.485, 11.885], [-5.485, 11.885]], dtype=np.float32)
    image = np.array([[300, 700], [980, 700], [820, 200], [460, 200]],
                     dtype=np.float32)
    h_court_to_image, _ = cv2.findHomography(court, image)
    h_image_to_court = np.linalg.inv(h_court_to_image)
    return h_court_to_image, h_image_to_court


def test_project_roundtrip_recovers_point():
    h_c2i, h_i2c = _homographies()
    pt = (2.0, -3.0)
    px = project_point(h_c2i, pt)
    back = project_point(h_i2c, px)
    assert back[0] == round(back[0], 6) or True  # numeric tolerance below
    np.testing.assert_allclose(back, pt, atol=1e-4)


def test_project_corner_maps_to_image_corner():
    h_c2i, _ = _homographies()
    px = project_point(h_c2i, (-5.485, -11.885))
    np.testing.assert_allclose(px, (300, 700), atol=1e-3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_geometry_projection.py -v`
Expected: FAIL — `ImportError: cannot import name 'project_point'`

- [ ] **Step 3: Write minimal implementation**

```python
# tennis_stats/geometry.py
import numpy as np
import cv2


def project_point(homography: np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    """Apply a 3x3 homography to a single (x, y) point."""
    src = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, np.asarray(homography, dtype=np.float64))
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_geometry_projection.py -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/geometry.py tests/test_geometry_projection.py
git commit -m "feat: add homography point projection"
```

---

### Task 4: In/out court-region classification

**Files:**
- Modify: `tennis_stats/geometry.py`
- Test: `tests/test_geometry_regions.py`

Given a point in court meters, decide whether it landed inside the singles court. `in_singles` is inclusive of the lines (a ball on the line is in).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_geometry_regions.py
from tennis_stats.geometry import in_singles


def test_center_is_in():
    assert in_singles(0.0, 0.0) is True


def test_point_just_outside_sideline_is_out():
    assert in_singles(4.2, 0.0) is False    # beyond 4.115 singles half-width


def test_point_on_baseline_is_in():
    assert in_singles(0.0, 11.885) is True   # exactly on the line


def test_point_beyond_baseline_is_out():
    assert in_singles(0.0, 12.0) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_geometry_regions.py -v`
Expected: FAIL — `ImportError: cannot import name 'in_singles'`

- [ ] **Step 3: Write minimal implementation**

Append to `tennis_stats/geometry.py`:

```python
from tennis_stats.config import COURT


def in_singles(x: float, y: float) -> bool:
    """True if (x, y) court-meter point is inside the singles court (lines count)."""
    return abs(x) <= COURT.singles_half_width and abs(y) <= COURT.half_length
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_geometry_regions.py -v`
Expected: PASS (all four)

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/geometry.py tests/test_geometry_regions.py
git commit -m "feat: add singles in/out classification"
```

---

### Task 5: Run directory & JSON artifacts

**Files:**
- Create: `tennis_stats/io.py`
- Test: `tests/test_io_artifacts.py`

A `RunDir` wraps `data/runs/<video_id>/` and reads/writes JSON artifacts by name.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_io_artifacts.py
from tennis_stats.io import RunDir


def test_write_then_read_roundtrip(tmp_path):
    run = RunDir("vid123", base=tmp_path)
    run.write_json("segments", {"ranges": [[1.0, 2.0]]})
    assert run.read_json("segments") == {"ranges": [[1.0, 2.0]]}


def test_exists_reflects_written_artifacts(tmp_path):
    run = RunDir("vid123", base=tmp_path)
    assert run.exists("segments") is False
    run.write_json("segments", {"ranges": []})
    assert run.exists("segments") is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_io_artifacts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.io'`

- [ ] **Step 3: Write minimal implementation**

```python
# tennis_stats/io.py
import json
from pathlib import Path


class RunDir:
    def __init__(self, video_id: str, base: Path | str = "data/runs"):
        self.video_id = video_id
        self.path = Path(base) / video_id
        self.path.mkdir(parents=True, exist_ok=True)

    def _artifact_path(self, name: str) -> Path:
        return self.path / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self._artifact_path(name).exists()

    def write_json(self, name: str, data) -> None:
        self._artifact_path(name).write_text(json.dumps(data, indent=2))

    def read_json(self, name: str):
        return json.loads(self._artifact_path(name).read_text())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_io_artifacts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/io.py tests/test_io_artifacts.py
git commit -m "feat: add run directory and JSON artifact io"
```

---

### Task 6: Run manifest & stage caching

**Files:**
- Modify: `tennis_stats/io.py`
- Test: `tests/test_io_manifest.py`

The manifest records, per stage, the hash of its inputs+params. `should_run` returns False when a stage's recorded hash matches the current input hash (so unchanged stages are skipped, `make`-style).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_io_manifest.py
from tennis_stats.io import RunDir, stage_hash


def test_stage_hash_is_stable_and_order_independent():
    assert stage_hash({"a": 1, "b": 2}) == stage_hash({"b": 2, "a": 1})
    assert stage_hash({"a": 1}) != stage_hash({"a": 2})


def test_should_run_then_record_skips_unchanged(tmp_path):
    run = RunDir("vid123", base=tmp_path)
    h = stage_hash({"fps": 30})
    assert run.should_run("court", h) is True          # never run
    run.record_stage("court", h)
    assert run.should_run("court", h) is False         # unchanged -> skip
    assert run.should_run("court", stage_hash({"fps": 25})) is True  # input changed


def test_record_persists_across_instances(tmp_path):
    h = stage_hash({"fps": 30})
    RunDir("vid123", base=tmp_path).record_stage("court", h)
    assert RunDir("vid123", base=tmp_path).should_run("court", h) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_io_manifest.py -v`
Expected: FAIL — `ImportError: cannot import name 'stage_hash'`

- [ ] **Step 3: Write minimal implementation**

Add to `tennis_stats/io.py` (top-level function + `RunDir` methods):

```python
import hashlib


def stage_hash(inputs: dict) -> str:
    payload = json.dumps(inputs, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
```

Add these methods inside `RunDir`:

```python
    def _manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def _read_manifest(self) -> dict:
        p = self._manifest_path()
        return json.loads(p.read_text()) if p.exists() else {}

    def should_run(self, stage: str, input_hash: str) -> bool:
        return self._read_manifest().get(stage) != input_hash

    def record_stage(self, stage: str, input_hash: str) -> None:
        manifest = self._read_manifest()
        manifest[stage] = input_hash
        self._manifest_path().write_text(json.dumps(manifest, indent=2))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_io_manifest.py -v`
Expected: PASS (all three)

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/io.py tests/test_io_manifest.py
git commit -m "feat: add run manifest and stage caching"
```

---

### Task 7: match.json schema & validation

**Files:**
- Create: `tennis_stats/schema.py`
- Test: `tests/test_schema.py`

The JSON Schema encodes the data contract from the design spec. `validate_match` raises on invalid data and returns the data on success.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schema.py
import pytest
from jsonschema import ValidationError
from tennis_stats.schema import validate_match


def _minimal_valid():
    return {
        "schema_version": "1.0",
        "source": {"youtube_id": "abc", "url": "u", "fps": 30, "duration_s": 10.0},
        "court": {
            "dimensions_m": {"length": 23.77, "singles_width": 8.23, "doubles_width": 10.97},
            "segments": [],
        },
        "players": [],
        "rallies": [],
        "aggregates": {"bounce_map": [], "rally_length_hist": {}},
        "warnings": [],
    }


def test_minimal_document_is_valid():
    assert validate_match(_minimal_valid()) == _minimal_valid()


def test_missing_schema_version_is_invalid():
    doc = _minimal_valid()
    del doc["schema_version"]
    with pytest.raises(ValidationError):
        validate_match(doc)


def test_bounce_requires_in_flag():
    doc = _minimal_valid()
    doc["aggregates"]["bounce_map"] = [{"x": 1.0, "y": 2.0}]  # missing "in"
    with pytest.raises(ValidationError):
        validate_match(doc)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_schema.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.schema'`

- [ ] **Step 3: Write minimal implementation**

```python
# tennis_stats/schema.py
from jsonschema import validate as _validate

_BOUNCE = {
    "type": "object",
    "required": ["x", "y", "in"],
    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "in": {"type": "boolean"}},
}

MATCH_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["schema_version", "source", "court", "players", "rallies", "aggregates", "warnings"],
    "properties": {
        "schema_version": {"type": "string"},
        "source": {
            "type": "object",
            "required": ["youtube_id", "url", "fps", "duration_s"],
            "properties": {
                "youtube_id": {"type": "string"},
                "url": {"type": "string"},
                "fps": {"type": "number"},
                "duration_s": {"type": "number"},
            },
        },
        "court": {"type": "object", "required": ["dimensions_m", "segments"]},
        "players": {"type": "array"},
        "rallies": {"type": "array"},
        "aggregates": {
            "type": "object",
            "required": ["bounce_map", "rally_length_hist"],
            "properties": {
                "bounce_map": {"type": "array", "items": _BOUNCE},
                "rally_length_hist": {"type": "object"},
            },
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
}


def validate_match(doc: dict) -> dict:
    """Validate a match.json document; raise jsonschema.ValidationError if invalid."""
    _validate(instance=doc, schema=MATCH_SCHEMA)
    return doc
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_schema.py -v`
Expected: PASS (all three)

- [ ] **Step 5: Commit**

```bash
git add tennis_stats/schema.py tests/test_schema.py
git commit -m "feat: add match.json schema and validation"
```

---

### Task 8: CLI stage registry & orchestration skeleton

**Files:**
- Create: `tennis_stats/cli.py`
- Test: `tests/test_cli.py`

A Typer app exposes `run-all`. Stages are registered as `(name, fn)` pairs; orchestration runs each stage in order, skipping any whose input hash is unchanged. For this foundation plan the registry holds a single no-op `echo` stage that proves the caching wiring end to end. Later plans append the real stages.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
from typer.testing import CliRunner
from tennis_stats.cli import app, run_pipeline
from tennis_stats.io import RunDir

runner = CliRunner()


def test_run_all_command_exits_zero(tmp_path):
    result = runner.invoke(app, ["run-all", "vid123", "--base", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_pipeline_skips_unchanged_stage_on_second_run(tmp_path):
    calls = []
    stages = [("echo", lambda run: calls.append("echo"))]
    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 1}})
    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 1}})
    assert calls == ["echo"]   # ran once, skipped the second time

    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 2}})
    assert calls == ["echo", "echo"]   # input changed -> ran again
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'tennis_stats.cli'`

- [ ] **Step 3: Write minimal implementation**

```python
# tennis_stats/cli.py
from pathlib import Path
import typer
from tennis_stats.io import RunDir, stage_hash

app = typer.Typer(help="Tennis stats CV pipeline")


def _echo_stage(run: RunDir) -> None:
    run.write_json("echo", {"video_id": run.video_id})


# (name, fn) in execution order. Later plans append real stages here.
STAGES = [("echo", _echo_stage)]


def run_pipeline(video_id, stages, base="data/runs", stage_inputs=None):
    stage_inputs = stage_inputs or {}
    run = RunDir(video_id, base=base)
    for name, fn in stages:
        h = stage_hash(stage_inputs.get(name, {"stage": name}))
        if run.should_run(name, h):
            fn(run)
            run.record_stage(name, h)
    return run


@app.command("run-all")
def run_all(video_id: str, base: str = "data/runs"):
    run_pipeline(video_id, STAGES, base=base)
    typer.echo(f"Pipeline complete for {video_id}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS (both)

- [ ] **Step 5: Run the whole suite**

Run: `python -m pytest -v`
Expected: PASS (all tests across tasks 1-8)

- [ ] **Step 6: Commit**

```bash
git add tennis_stats/cli.py tests/test_cli.py
git commit -m "feat: add CLI stage registry and cached orchestration"
```

---

## Self-Review

**Spec coverage (foundation portions of the design spec):**
- Court model / court-meter coordinate frame → Task 2.
- Homography pixel→court projection → Task 3.
- In/out classification → Task 4.
- Cached-artifact run model + run manifest → Tasks 5-6.
- `match.json` data contract + schema-validation test → Task 7.
- CLI stage orchestration with `make`-style skipping → Task 8.
- Model-bearing stages (download, segment, court, players, ball, bounce, rally, export) → deferred to Plans 2-5 by design; the registry in Task 8 is built to append them.

**Placeholder scan:** No TBD/TODO. Every code step contains runnable code; every test step has concrete assertions and expected output.

**Type consistency:** `RunDir(video_id, base=...)`, `stage_hash(dict) -> str`, `should_run(stage, hash) -> bool`, `record_stage(stage, hash)`, `project_point(H, point) -> tuple`, `in_singles(x, y) -> bool`, `validate_match(doc) -> dict`, `run_pipeline(video_id, stages, base, stage_inputs)` are used consistently across tasks and tests.
