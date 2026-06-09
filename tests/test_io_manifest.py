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


def test_manifest_does_not_collide_with_manifest_artifact(tmp_path):
    run = RunDir("vid123", base=tmp_path)
    h = stage_hash({"fps": 30})
    run.record_stage("court", h)
    run.write_json("manifest", {"unrelated": "artifact"})   # must not clobber the cache
    assert run.should_run("court", h) is False
    assert run.read_json("manifest") == {"unrelated": "artifact"}
