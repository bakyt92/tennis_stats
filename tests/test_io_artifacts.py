import pytest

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


def test_read_missing_artifact_raises_with_name(tmp_path):
    run = RunDir("vid123", base=tmp_path)
    with pytest.raises(FileNotFoundError, match="segments"):
        run.read_json("segments")
