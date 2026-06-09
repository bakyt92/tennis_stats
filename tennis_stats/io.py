import json
from pathlib import Path


class RunDir:
    def __init__(self, video_id: str, base: Path | str = "data/runs"):
        self.video_id = video_id
        self.path = Path(base) / video_id
        self.path.mkdir(parents=True, exist_ok=True)

    def _artifact_path(self, name: str) -> Path:
        return self.path / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self._artifact_path(name).exists()

    def write_json(self, name: str, data) -> None:
        self._artifact_path(name).write_text(json.dumps(data, indent=2))

    def read_json(self, name: str):
        return json.loads(self._artifact_path(name).read_text())
