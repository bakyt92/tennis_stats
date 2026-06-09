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


def test_wrong_schema_version_is_invalid():
    doc = _minimal_valid()
    doc["schema_version"] = "2.0"
    with pytest.raises(ValidationError):
        validate_match(doc)


def test_bounce_requires_in_flag():
    doc = _minimal_valid()
    doc["aggregates"]["bounce_map"] = [{"x": 1.0, "y": 2.0}]  # missing "in"
    with pytest.raises(ValidationError):
        validate_match(doc)
