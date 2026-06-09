from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from tennis_stats.io import RunDir, stage_hash

Stage = tuple[str, Callable[[RunDir], None]]

app = typer.Typer(help="Tennis stats CV pipeline")


@app.callback()
def _main() -> None:
    """Tennis stats CV pipeline."""


def _echo_stage(run: RunDir) -> None:
    run.write_json("echo", {"video_id": run.video_id})


# (name, fn) in execution order. Later plans append real stages here.
STAGES: list[Stage] = [("echo", _echo_stage)]


def run_pipeline(
    video_id: str,
    stages: list[Stage],
    base: str | Path = "data/runs",
    stage_inputs: dict[str, dict[str, Any]] | None = None,
) -> RunDir:
    stage_inputs = stage_inputs or {}
    run = RunDir(video_id, base=base)
    for name, fn in stages:
        h = stage_hash(stage_inputs.get(name, {"stage": name}))
        if run.should_run(name, h):
            fn(run)
            run.record_stage(name, h)
    return run


@app.command("run-all")
def run_all(video_id: str, base: str = "data/runs") -> None:
    run_pipeline(video_id, STAGES, base=base)
    typer.echo(f"Pipeline complete for {video_id}")


if __name__ == "__main__":
    app()
