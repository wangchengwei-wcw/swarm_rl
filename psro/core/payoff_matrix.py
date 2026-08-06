from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class PayoffMatrix:
    def __init__(
        self,
        pursuer_ids: list[str] | None = None,
        evader_ids: list[str] | None = None,
        values: np.ndarray | None = None,
        stats: Mapping[str, Any] | None = None,
    ) -> None:
        self.pursuer_ids = list(pursuer_ids or [])
        self.evader_ids = list(evader_ids or [])
        self._validate_ids()
        expected_shape = (len(self.pursuer_ids), len(self.evader_ids))
        if values is None:
            self.values = np.full(expected_shape, np.nan, dtype=np.float64)
        else:
            self.values = np.asarray(values, dtype=np.float64)
            if self.values.shape != expected_shape:
                raise ValueError(
                    f"Payoff shape {self.values.shape} does not match IDs {expected_shape}"
                )
        self.stats: dict[str, Any] = dict(stats or {})

    def _validate_ids(self) -> None:
        if len(set(self.pursuer_ids)) != len(self.pursuer_ids):
            raise ValueError("pursuer strategy IDs must be unique")
        if len(set(self.evader_ids)) != len(self.evader_ids):
            raise ValueError("evader strategy IDs must be unique")

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @staticmethod
    def pair_key(pursuer_id: str, evader_id: str) -> str:
        return f"{pursuer_id}::{evader_id}"

    def align(self, pursuer_ids: list[str], evader_ids: list[str]) -> None:
        pursuer_ids = list(pursuer_ids)
        evader_ids = list(evader_ids)
        if self.pursuer_ids != pursuer_ids[: len(self.pursuer_ids)]:
            raise ValueError("Existing pursuer payoff rows cannot be reordered or removed")
        if self.evader_ids != evader_ids[: len(self.evader_ids)]:
            raise ValueError("Existing evader payoff columns cannot be reordered or removed")
        new_values = np.full((len(pursuer_ids), len(evader_ids)), np.nan, dtype=np.float64)
        new_values[: self.shape[0], : self.shape[1]] = self.values
        self.pursuer_ids = pursuer_ids
        self.evader_ids = evader_ids
        self.values = new_values
        self._validate_ids()

    def set_result(
        self,
        pursuer_id: str,
        evader_id: str,
        payoff: float,
        stats: Mapping[str, Any] | None = None,
        *,
        overwrite: bool = False,
    ) -> None:
        if not np.isfinite(payoff):
            raise ValueError(f"payoff must be finite, got {payoff}")
        row = self.pursuer_ids.index(pursuer_id)
        col = self.evader_ids.index(evader_id)
        if np.isfinite(self.values[row, col]) and not overwrite:
            raise ValueError(f"Payoff already exists for {pursuer_id} vs {evader_id}")
        self.values[row, col] = float(payoff)
        payload = dict(stats or {})
        payload["payoff"] = float(payoff)
        self.stats[self.pair_key(pursuer_id, evader_id)] = payload

    def get_payoff(self, pursuer_id: str, evader_id: str) -> float:
        return float(
            self.values[
                self.pursuer_ids.index(pursuer_id),
                self.evader_ids.index(evader_id),
            ]
        )

    def missing_pairs(self) -> list[tuple[str, str]]:
        rows, cols = np.where(~np.isfinite(self.values))
        return [
            (self.pursuer_ids[int(row)], self.evader_ids[int(col)])
            for row, col in zip(rows, cols)
        ]

    def is_complete(self) -> bool:
        return bool(np.isfinite(self.values).all())

    def save(self, matrix_path: str | Path, stats_path: str | Path) -> None:
        matrix_path = Path(matrix_path)
        stats_path = Path(stats_path)
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.parent.mkdir(parents=True, exist_ok=True)

        matrix_payload = {
            "version": 1,
            "pursuer_ids": self.pursuer_ids,
            "evader_ids": self.evader_ids,
            "values": self.values.tolist(),
        }
        if matrix_path.suffix == ".npy":
            fd, temp_path = tempfile.mkstemp(
                prefix=f".{matrix_path.name}.", suffix=".tmp", dir=matrix_path.parent
            )
            try:
                with os.fdopen(fd, "wb") as file:
                    np.save(file, self.values, allow_pickle=False)
                os.replace(temp_path, matrix_path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            self._atomic_json_write(
                matrix_path.with_suffix(".ids.json"),
                {
                    "version": 1,
                    "pursuer_ids": self.pursuer_ids,
                    "evader_ids": self.evader_ids,
                },
            )
        else:
            self._atomic_json_write(matrix_path, matrix_payload)
        self._atomic_json_write(stats_path, self.stats)

    @staticmethod
    def _atomic_json_write(path: Path, payload: Any) -> None:
        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
                file.write("\n")
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @classmethod
    def load(cls, matrix_path: str | Path, stats_path: str | Path) -> "PayoffMatrix":
        matrix_path = Path(matrix_path)
        if matrix_path.suffix == ".npy":
            values = np.load(matrix_path, allow_pickle=False)
            with matrix_path.with_suffix(".ids.json").open(
                "r", encoding="utf-8"
            ) as file:
                matrix_payload = json.load(file)
            matrix_payload["values"] = values
        else:
            with matrix_path.open("r", encoding="utf-8") as file:
                matrix_payload = json.load(file)
        if matrix_payload.get("version") != 1:
            raise ValueError(
                f"Unsupported payoff matrix version: {matrix_payload.get('version')}"
            )
        stats: dict[str, Any] = {}
        stats_path = Path(stats_path)
        if stats_path.exists():
            with stats_path.open("r", encoding="utf-8") as file:
                stats = json.load(file)
        return cls(
            pursuer_ids=matrix_payload["pursuer_ids"],
            evader_ids=matrix_payload["evader_ids"],
            values=np.asarray(matrix_payload["values"], dtype=np.float64),
            stats=stats,
        )
