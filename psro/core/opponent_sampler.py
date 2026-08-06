from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np


class OpponentSampler:
    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._counts: Counter[str] = Counter()
        self._total = 0

    @staticmethod
    def validate_probabilities(
        strategy_ids: Sequence[str],
        probabilities: np.ndarray | Sequence[float],
        *,
        tolerance: float = 1e-8,
    ) -> np.ndarray:
        ids = list(strategy_ids)
        probs = np.asarray(probabilities, dtype=np.float64)
        if not ids:
            raise ValueError("strategy_ids must be non-empty")
        if len(set(ids)) != len(ids):
            raise ValueError("strategy_ids must be unique")
        if probs.shape != (len(ids),):
            raise ValueError(
                f"Expected {len(ids)} probabilities, got shape {probs.shape}"
            )
        if not np.isfinite(probs).all():
            raise ValueError("probabilities must all be finite")
        if np.any(probs < -tolerance):
            raise ValueError("probabilities must be non-negative")
        probs = np.clip(probs, 0.0, None)
        total = float(probs.sum())
        if not np.isclose(total, 1.0, atol=tolerance, rtol=0.0):
            raise ValueError(f"probabilities must sum to 1, got {total}")
        return probs / total

    def sample(
        self,
        strategy_ids: Sequence[str],
        probabilities: np.ndarray | Sequence[float],
        num_samples: int,
    ) -> list[str]:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        ids = list(strategy_ids)
        probs = self.validate_probabilities(ids, probabilities)
        indices = self._rng.choice(len(ids), size=num_samples, replace=True, p=probs)
        samples = [ids[int(index)] for index in indices]
        self._counts.update(samples)
        self._total += len(samples)
        return samples

    def observed_probabilities(self, strategy_ids: Sequence[str]) -> np.ndarray:
        ids = list(strategy_ids)
        if self._total == 0:
            return np.zeros(len(ids), dtype=np.float64)
        return np.asarray(
            [self._counts[strategy_id] / self._total for strategy_id in ids],
            dtype=np.float64,
        )

    def sampling_counts(self) -> dict[str, int]:
        return dict(self._counts)

    def reset_statistics(self) -> None:
        self._counts.clear()
        self._total = 0
