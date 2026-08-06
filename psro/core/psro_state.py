from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class PSROState:
    run_name: str
    current_round: int = 0
    phase: str = "initialized"
    pursuer_meta_strategy: list[float] = field(default_factory=list)
    evader_meta_strategy: list[float] = field(default_factory=list)
    game_value: float | None = None
    config_path: str | None = None
    seed: int = 0
    pending_round: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(asdict(self), file, indent=2, ensure_ascii=False, allow_nan=False)
                file.write("\n")
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @classmethod
    def load(cls, path: str | Path) -> "PSROState":
        with Path(path).open("r", encoding="utf-8") as file:
            payload: Mapping[str, Any] = json.load(file)
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported PSRO state version: {payload.get('version')}")
        return cls(**payload)
