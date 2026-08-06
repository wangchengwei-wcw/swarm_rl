from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


VALID_PLAYERS = {"pursuer", "evader"}
VALID_STRATEGY_TYPES = {"checkpoint", "rule_based"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class StrategyMetadata:
    strategy_id: str
    player: str
    strategy_type: str
    round: int
    is_frozen: bool = True
    checkpoint_path: str | None = None
    parent_strategy_id: str | None = None
    algorithm: str | None = None
    config_path: str | None = None
    controller: str | None = None
    controller_config: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.strategy_id:
            raise ValueError("strategy_id must be non-empty")
        if self.player not in VALID_PLAYERS:
            raise ValueError(f"player must be one of {sorted(VALID_PLAYERS)}, got {self.player!r}")
        if self.strategy_type not in VALID_STRATEGY_TYPES:
            raise ValueError(
                f"strategy_type must be one of {sorted(VALID_STRATEGY_TYPES)}, "
                f"got {self.strategy_type!r}"
            )
        if self.round < 0:
            raise ValueError("round must be non-negative")
        if not self.is_frozen:
            raise ValueError("formal PSRO strategies must be frozen")
        if self.strategy_type == "checkpoint" and not self.checkpoint_path:
            raise ValueError("checkpoint strategies require checkpoint_path")
        if self.strategy_type == "rule_based" and not self.controller:
            raise ValueError("rule-based strategies require controller")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StrategyMetadata":
        known = {
            "strategy_id",
            "player",
            "strategy_type",
            "round",
            "is_frozen",
            "checkpoint_path",
            "parent_strategy_id",
            "algorithm",
            "config_path",
            "controller",
            "controller_config",
            "created_at",
            "extra",
        }
        payload = dict(data)
        unknown = {key: payload.pop(key) for key in list(payload) if key not in known}
        payload.setdefault("extra", {}).update(unknown)
        return cls(**payload)

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict[str, Any]:
        payload = asdict(self)
        if relative_to is not None:
            base = Path(relative_to).resolve()
            for key in ("checkpoint_path", "config_path"):
                value = payload.get(key)
                if value:
                    path = Path(value).expanduser().resolve()
                    try:
                        payload[key] = str(path.relative_to(base))
                    except ValueError:
                        payload[key] = str(path)
        return payload

    def resolve_paths(self, base_dir: str | Path) -> "StrategyMetadata":
        payload = self.to_dict()
        base = Path(base_dir).resolve()
        for key in ("checkpoint_path", "config_path"):
            value = payload.get(key)
            if value and not Path(value).is_absolute():
                payload[key] = str((base / value).resolve())
        return StrategyMetadata.from_dict(payload)
