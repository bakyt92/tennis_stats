from jsonschema import validate as _validate

SCHEMA_VERSION = "1.0"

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
        "schema_version": {"const": SCHEMA_VERSION},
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
