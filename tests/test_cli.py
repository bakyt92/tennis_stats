from typer.testing import CliRunner
from tennis_stats.cli import app, run_pipeline

runner = CliRunner()


def test_run_all_command_exits_zero(tmp_path):
    result = runner.invoke(app, ["run-all", "vid123", "--base", str(tmp_path)])
    assert result.exit_code == 0, result.output


def test_run_all_without_video_id_fails():
    result = runner.invoke(app, ["run-all"])
    assert result.exit_code != 0


def test_pipeline_skips_unchanged_stage_on_second_run(tmp_path):
    calls = []
    stages = [("echo", lambda run: calls.append("echo"))]
    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 1}})
    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 1}})
    assert calls == ["echo"]   # ran once, skipped the second time

    run_pipeline("vid123", stages, base=tmp_path, stage_inputs={"echo": {"v": 2}})
    assert calls == ["echo", "echo"]   # input changed -> ran again
