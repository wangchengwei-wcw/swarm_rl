from __future__ import annotations

import math
import warnings
from typing import Mapping, Sequence

import numpy as np
import torch

from .rho_scheduler import rho_at_progress


class HybridOpponentSampler:
    """Build and sample latest/uniform/Nash/competence/hybrid distributions."""

    VALID_MODES = {"latest", "uniform", "nash", "competence", "hybrid"}
    VERSION = 1

    def __init__(
        self,
        *,
        mode: str = "hybrid",
        temperature: float = 0.3,
        uniform_epsilon: float = 0.1,
        rho_schedule: str = "linear",
        rho_initial: float = 0.4,
        rho_final: float = 0.0,
        apf_retention_enabled: bool = True,
        apf_opponent_id: str = "evader_000_apf",
        apf_min_probability: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self.mode = str(mode).lower()
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(self.VALID_MODES)}")
        self.temperature = float(temperature)
        self.uniform_epsilon = float(uniform_epsilon)
        self.rho_schedule = str(rho_schedule).lower()
        self.rho_initial = float(rho_initial)
        self.rho_final = float(rho_final)
        self.apf_retention_enabled = bool(apf_retention_enabled)
        self.apf_opponent_id = str(apf_opponent_id)
        self.apf_min_probability = float(apf_min_probability)
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= self.uniform_epsilon <= 1.0:
            raise ValueError("uniform_epsilon must be in [0, 1]")
        if not 0.0 <= self.apf_min_probability <= 1.0:
            raise ValueError("apf_min_probability must be in [0, 1]")
        rho_at_progress(
            0.0,
            schedule=self.rho_schedule,
            initial=self.rho_initial,
            final=self.rho_final,
        )
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(0 if seed is None else int(seed))
        self.opponent_ids: list[str] = []
        self.nash_probabilities = np.empty(0, dtype=np.float64)
        self.competence_probabilities = np.empty(0, dtype=np.float64)
        self.final_probabilities = np.empty(0, dtype=np.float64)
        self.rho = 0.0

    @staticmethod
    def _normalize_nash(
        opponent_ids: Sequence[str], probabilities: Sequence[float]
    ) -> np.ndarray:
        ids = list(opponent_ids)
        values = np.asarray(probabilities, dtype=np.float64)
        if values.shape != (len(ids),):
            raise ValueError(
                f"Nash probability length {values.shape} does not match "
                f"opponent pool length {len(ids)}"
            )
        if not np.isfinite(values).all():
            warnings.warn(
                "Nash probabilities contain NaN/Inf; using a uniform distribution",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        if np.any(values < 0.0):
            warnings.warn(
                "Negative Nash probabilities were clipped to zero",
                RuntimeWarning,
                stacklevel=2,
            )
            values = np.clip(values, 0.0, None)
        total = float(values.sum())
        if not math.isfinite(total) or total <= 0.0:
            warnings.warn(
                "Nash probabilities have non-positive mass; using uniform",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        return values / total

    def _competence_distribution(
        self,
        opponent_ids: Sequence[str],
        competence_scores: Mapping[str, float],
    ) -> np.ndarray:
        scores = []
        invalid = False
        for opponent_id in opponent_ids:
            value = competence_scores.get(opponent_id, 0.0)
            if value is None or not math.isfinite(float(value)):
                invalid = True
                value = 0.0
            scores.append(float(value))
        if invalid:
            warnings.warn(
                "Invalid competence priority replaced with neutral score 0",
                RuntimeWarning,
                stacklevel=2,
            )
        logits = torch.as_tensor(scores, dtype=torch.float64) / self.temperature
        logits = logits - logits.max()
        probabilities = torch.softmax(logits, dim=0).cpu().numpy()
        uniform = np.full(len(opponent_ids), 1.0 / len(opponent_ids))
        return (1.0 - self.uniform_epsilon) * probabilities + self.uniform_epsilon * uniform

    def _apply_apf_floor(
        self, opponent_ids: Sequence[str], probabilities: np.ndarray
    ) -> np.ndarray:
        if (
            not self.apf_retention_enabled
            or self.apf_opponent_id not in opponent_ids
            or len(opponent_ids) == 1
        ):
            return probabilities
        index = list(opponent_ids).index(self.apf_opponent_id)
        floor = self.apf_min_probability
        if probabilities[index] >= floor:
            return probabilities
        result = probabilities.copy()
        other_mask = np.ones(len(result), dtype=bool)
        other_mask[index] = False
        other_mass = float(result[other_mask].sum())
        result[index] = floor
        if other_mass > 0.0:
            result[other_mask] *= (1.0 - floor) / other_mass
        else:
            result[other_mask] = (1.0 - floor) / other_mask.sum()
        return result

    def update_distribution(
        self,
        opponent_ids: Sequence[str],
        nash_probabilities: Sequence[float],
        competence_scores: Mapping[str, float],
        progress: float,
    ) -> dict[str, float]:
        ids = list(opponent_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("opponent_ids must be non-empty and unique")
        nash = self._normalize_nash(ids, nash_probabilities)
        competence = self._competence_distribution(ids, competence_scores)
        self.rho = rho_at_progress(
            progress,
            schedule=self.rho_schedule,
            initial=self.rho_initial,
            final=self.rho_final,
        )
        if len(ids) == 1:
            final = np.ones(1, dtype=np.float64)
        elif self.mode == "latest":
            final = np.zeros(len(ids), dtype=np.float64)
            final[-1] = 1.0
        elif self.mode == "uniform":
            final = np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        elif self.mode == "nash":
            final = nash.copy()
        elif self.mode == "competence":
            final = self._apply_apf_floor(ids, competence.copy())
        else:
            final = (1.0 - self.rho) * nash + self.rho * competence
            final = self._apply_apf_floor(ids, final)
        final = np.clip(final, 0.0, None)
        final /= float(final.sum())
        self.opponent_ids = ids
        self.nash_probabilities = nash
        self.competence_probabilities = competence
        self.final_probabilities = final
        return dict(zip(ids, final.tolist()))

    def sample(
        self,
        num_samples: int,
        generator: torch.Generator | None = None,
    ) -> list[str]:
        if not self.opponent_ids:
            raise RuntimeError("update_distribution must be called before sample")
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        indices = torch.multinomial(
            torch.as_tensor(self.final_probabilities, dtype=torch.float64),
            num_samples,
            replacement=True,
            generator=generator or self._generator,
        )
        return [self.opponent_ids[int(index)] for index in indices.tolist()]

    def state_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "opponent_ids": list(self.opponent_ids),
            "nash_probabilities": self.nash_probabilities.tolist(),
            "competence_probabilities": self.competence_probabilities.tolist(),
            "final_probabilities": self.final_probabilities.tolist(),
            "rho": self.rho,
            "generator_state": self._generator.get_state().tolist(),
        }

    def load_state_dict(self, state: Mapping) -> None:
        if int(state.get("version", -1)) != self.VERSION:
            raise ValueError(
                f"Unsupported hybrid sampler version: {state.get('version')}"
            )
        ids = list(state.get("opponent_ids", []))
        if ids:
            self.opponent_ids = ids
            self.nash_probabilities = self._normalize_nash(
                ids, state.get("nash_probabilities", [])
            )
            self.competence_probabilities = self._normalize_nash(
                ids, state.get("competence_probabilities", [])
            )
            self.final_probabilities = self._normalize_nash(
                ids, state.get("final_probabilities", [])
            )
        self.rho = float(state.get("rho", 0.0))
        generator_state = state.get("generator_state")
        if generator_state is not None:
            self._generator.set_state(torch.as_tensor(generator_state, dtype=torch.uint8))
