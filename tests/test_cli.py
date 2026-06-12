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
    assert runner.invoke(app, args).exit_code == 0
    runner.invoke(app, args + ["--force", "segment"])
    assert calls == ["d", "s", "s"]   # second invocation forces only segment


def test_run_all_invalid_force_is_handled_cleanly(tmp_path, monkeypatch):
    import tennis_stats.cli as cli

    monkeypatch.setattr(
        cli, "STAGES", [("download", lambda r, p: None), ("segment", lambda r, p: None)]
    )
    result = runner.invoke(
        app, ["run-all", "vid", "u", "--base", str(tmp_path), "--force", "bogus"]
    )
    assert result.exit_code != 0
    assert not isinstance(result.exception, ValueError)   # handled, not a raw traceback
