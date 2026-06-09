import hashlib
import json
from pathlib import Path
from typing import Any


def stage_hash(inputs: dict) -> str:
    payload = json.dumps(inputs, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


class RunDir:
    def __init__(self, video_id: str, base: Path | str = "data/runs"):
        self.video_id = video_id
        self.path = Path(base) / video_id
        self.path.mkdir(parents=True, exist_ok=True)

    def _artifact_path(self, name: str) -> Path:
        return self.path / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self._artifact_path(name).exists()

    def write_json(self, name: str, data: Any) -> None:
        self._artifact_path(name).write_text(json.dumps(data, indent=2))

    def read_json(self, name: str) -> Any:
        path = self._artifact_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Artifact '{name}' not found in {self.path}")
        return json.loads(path.read_text())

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
