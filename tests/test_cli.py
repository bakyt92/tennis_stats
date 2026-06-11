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


def test_run_all_command_wiring_exits_zero(tmp_path):
    result = runner.invoke(app, ["run-all", "vid", "--base", str(tmp_path)])
    assert result.exit_code == 0, result.output
