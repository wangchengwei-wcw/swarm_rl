from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from .policy_registry import StrategyMetadata, VALID_PLAYERS


class PolicyPool:
    def __init__(
        self,
        player: str,
        strategies: Iterable[StrategyMetadata | Mapping] | None = None,
    ) -> None:
        if player not in VALID_PLAYERS:
            raise ValueError(f"Unknown player {player!r}")
        self.player = player
        self._strategies: dict[str, StrategyMetadata] = {}
        for metadata in strategies or ():
            self.add_strategy(metadata)

    def __len__(self) -> int:
        return len(self._strategies)

    def __iter__(self) -> Iterator[StrategyMetadata]:
        return iter(self._strategies.values())

    def add_strategy(self, metadata: StrategyMetadata | Mapping) -> StrategyMetadata:
        strategy = (
            metadata
            if isinstance(metadata, StrategyMetadata)
            else StrategyMetadata.from_dict(metadata)
        )
        if strategy.player != self.player:
            raise ValueError(
                f"Cannot add {strategy.player!r} strategy to {self.player!r} pool"
            )
        if strategy.strategy_id in self._strategies:
            raise ValueError(f"Duplicate strategy_id: {strategy.strategy_id}")
        self._strategies[strategy.strategy_id] = strategy
        return strategy

    def get_strategy(self, strategy_id: str) -> StrategyMetadata:
        try:
            return self._strategies[strategy_id]
        except KeyError as exc:
            raise KeyError(f"Unknown {self.player} strategy: {strategy_id}") from exc

    def list_strategies(self) -> list[StrategyMetadata]:
        return list(self._strategies.values())

    def get_strategy_ids(self) -> list[str]:
        return list(self._strategies)

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict:
        return {
            "version": 1,
            "player": self.player,
            "strategies": [
                strategy.to_dict(relative_to=relative_to) for strategy in self
            ],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(relative_to=path.parent)
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, ensure_ascii=False)
                file.write("\n")
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @classmethod
    def load(cls, path: str | Path) -> "PolicyPool":
        path = Path(path)
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported policy pool version: {payload.get('version')}")
        pool = cls(player=payload["player"])
        for item in payload.get("strategies", []):
            strategy = StrategyMetadata.from_dict(item).resolve_paths(path.parent)
            pool.add_strategy(strategy)
        return pool
