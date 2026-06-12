# tennis_stats/cli.py
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from tennis_stats import config
from tennis_stats.io import RunDir, stage_hash
from tennis_stats.stages.download import download_stage
from tennis_stats.stages.segment import segment_stage

Stage = tuple[str, Callable[[RunDir, dict[str, Any]], None]]

app = typer.Typer(help="Tennis stats CV pipeline")


@app.callback()
def _main() -> None:
    """Tennis stats CV pipeline."""


# (name, fn) in execution order. Later plans append court/players/ball/etc.
STAGES: list[Stage] = [
    ("download", download_stage),
    ("segment", segment_stage),
]


def _forced_from(stages: list[Stage], force: str | None) -> set[str]:
    """Stage names that must run due to force, inclusive of the named stage onward."""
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
        # Append even when cached: downstream stages must see a stable chain entry.
        upstream.append(h)
    return run


@app.command("run-all")
def run_all(
    video_id: str = typer.Argument(..., help="Run identifier; names the cache dir under <base>/."),
    url: str = typer.Argument(..., help="YouTube URL to download and analyze."),
    base: str = typer.Option("data/runs", help="Base directory for cached run artifacts."),
    force: str | None = typer.Option(
        None, help="Force-rerun from this stage onward. One of: download, segment."
    ),
) -> None:
    params = {
        "download": {"url": url},
        "segment": {
            "sample_fps": config.SEGMENT_SAMPLE_FPS,
            "cut_threshold": config.CUT_THRESHOLD,
            "court_score_threshold": config.COURT_SCORE_THRESHOLD,
        },
    }
    try:
        run_pipeline(video_id, STAGES, base=base, params=params, force=force)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Pipeline complete for {video_id}")


if __name__ == "__main__":
    app()
