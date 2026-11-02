from __future__ import annotations

import math
import warnings
from typing import Mapping, Sequence

import numpy as np
import torch

from .rho_scheduler import rho_at_progress


class HybridOpponentSampler:
    """Build and sample the configured frozen-opponent distribution."""

    VALID_MODES = {
        "latest",
        "uniform",
        "nash",
        "competence",
        "hybrid",
        "pfsp",
        "amspbh",
        "amsdrl",
    }
    VERSION = 1

    def __init__(
        self,
        *,
        mode: str = "hybrid",
        temperature: float = 0.3,
        uniform_epsilon: float = 0.1,
        max_distribution_kl: float | None = 0.05,
        hedge_gamma: float = 0.7,
        hedge_eta: float = 2.0,
        pfsp_variant: str = "hard",
        pfsp_power: float = 2.0,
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
        self.max_distribution_kl = (
            None
            if self.mode not in {"competence", "hybrid", "pfsp"}
            or max_distribution_kl is None
            else float(max_distribution_kl)
        )
        self.hedge_gamma = float(hedge_gamma)
        self.hedge_eta = float(hedge_eta)
        self.pfsp_variant = str(pfsp_variant).lower()
        self.pfsp_power = float(pfsp_power)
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
        if (
            self.max_distribution_kl is not None
            and (not math.isfinite(self.max_distribution_kl) or self.max_distribution_kl <= 0.0)
        ):
            raise ValueError("max_distribution_kl must be positive or None")
        if self.mode == "amspbh" and not 0.0 <= self.hedge_gamma <= 1.0:
            raise ValueError("hedge_gamma must be in [0, 1]")
        if self.mode == "amspbh" and self.hedge_eta < 0.0:
            raise ValueError("hedge_eta must be non-negative")
        if self.mode == "pfsp" and self.pfsp_variant not in {"hard", "var"}:
            raise ValueError("pfsp_variant must be hard or var")
        if self.mode == "pfsp" and (not math.isfinite(self.pfsp_power) or self.pfsp_power <= 0.0):
            raise ValueError("pfsp_power must be finite and positive")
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
        self.amspbh_probabilities = np.empty(0, dtype=np.float64)
        self.pfsp_probabilities = np.empty(0, dtype=np.float64)
        self.unconstrained_probabilities = np.empty(0, dtype=np.float64)
        self.final_probabilities = np.empty(0, dtype=np.float64)
        self.candidate_distribution_kl = 0.0
        self.distribution_kl = 0.0
        self.kl_limited = False
        self.rho = 0.0

    @staticmethod
    def _distribution_kl(new: np.ndarray, old: np.ndarray) -> float:
        """Return D_KL(new || old), with finite support protection."""
        support = new > 0.0
        if not np.any(support):
            return 0.0
        old_safe = np.clip(old, 1e-12, None)
        value = np.sum(
            new[support]
            * (np.log(new[support]) - np.log(old_safe[support]))
        )
        return max(float(value), 0.0)

    def _apply_kl_constraint(
        self,
        previous: np.ndarray,
        candidate: np.ndarray,
    ) -> np.ndarray:
        self.candidate_distribution_kl = self._distribution_kl(
            candidate, previous
        )
        self.distribution_kl = self.candidate_distribution_kl
        self.kl_limited = False
        if (
            self.max_distribution_kl is None
            or self.candidate_distribution_kl <= self.max_distribution_kl
        ):
            return candidate

        # Project along the previous-to-candidate segment. This preserves the
        # candidate's ordering while bounding the curriculum distribution jump.
        lower, upper = 0.0, 1.0
        for _ in range(64):
            coefficient = (lower + upper) * 0.5
            proposal = previous + coefficient * (candidate - previous)
            if (
                self._distribution_kl(proposal, previous)
                <= self.max_distribution_kl
            ):
                lower = coefficient
            else:
                upper = coefficient
        constrained = previous + lower * (candidate - previous)
        constrained = np.clip(constrained, 0.0, None)
        constrained /= float(constrained.sum())
        self.distribution_kl = self._distribution_kl(constrained, previous)
        self.kl_limited = True
        return constrained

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

    def _pfsp_distribution(
        self, opponent_ids: Sequence[str], win_rates: Mapping[str, float]
    ) -> np.ndarray:
        wins = np.asarray([float(win_rates.get(key, 0.5)) for key in opponent_ids], dtype=np.float64)
        if not np.isfinite(wins).all():
            raise ValueError("PFSP win rates must be finite")
        wins = np.clip(wins, 0.0, 1.0)
        weights = (np.power(1.0 - wins, self.pfsp_power)
                   if self.pfsp_variant == "hard" else wins * (1.0 - wins))
        uniform = np.full(len(opponent_ids), 1.0 / len(opponent_ids))
        total = float(weights.sum())
        distribution = uniform if total <= 0.0 else weights / total
        return (1.0 - self.uniform_epsilon) * distribution + self.uniform_epsilon * uniform

    def _amspbh_distribution(
        self,
        opponent_ids: Sequence[str],
        win_rates: Mapping[str, float],
    ) -> np.ndarray:
        """Equation (12): uniform exploration plus powered challenge scores."""
        wins = np.asarray(
            [float(win_rates.get(opponent_id, 0.5)) for opponent_id in opponent_ids],
            dtype=np.float64,
        )
        if not np.isfinite(wins).all():
            raise ValueError("AMSPBH win rates must be finite")
        wins = np.clip(wins, 0.0, 1.0)
        uniform = np.full(len(opponent_ids), 1.0 / len(opponent_ids))
        if self.hedge_eta == 0.0:
            challenge_distribution = uniform
        else:
            powered_challenges = np.power(1.0 - wins, self.hedge_eta)
            total = float(powered_challenges.sum())
            challenge_distribution = (
                uniform if total <= 0.0 else powered_challenges / total
            )
        return (
            self.hedge_gamma * uniform
            + (1.0 - self.hedge_gamma) * challenge_distribution
        )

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
        *,
        win_rates: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        ids = list(opponent_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("opponent_ids must be non-empty and unique")
        nash = self._normalize_nash(ids, nash_probabilities)
        competence = self._competence_distribution(ids, competence_scores)
        amspbh = (
            self._amspbh_distribution(ids, win_rates or {})
            if self.mode == "amspbh"
            else np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        )
        pfsp = (self._pfsp_distribution(ids, win_rates or {}) if self.mode == "pfsp"
                else np.full(len(ids), 1.0 / len(ids), dtype=np.float64))
        self.rho = rho_at_progress(
            progress,
            schedule=self.rho_schedule,
            initial=self.rho_initial,
            final=self.rho_final,
        )
        if len(ids) == 1:
            candidate = np.ones(1, dtype=np.float64)
        elif self.mode in {"latest", "amsdrl"}:
            candidate = np.zeros(len(ids), dtype=np.float64)
            candidate[-1] = 1.0
        elif self.mode == "uniform":
            candidate = np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
        elif self.mode == "nash":
            candidate = nash.copy()
        elif self.mode == "competence":
            candidate = self._apply_apf_floor(ids, competence.copy())
        elif self.mode == "hybrid":
            candidate = (1.0 - self.rho) * nash + self.rho * competence
            candidate = self._apply_apf_floor(ids, candidate)
        elif self.mode == "pfsp":
            candidate = self._apply_apf_floor(ids, pfsp.copy())
        else:
            candidate = amspbh
        candidate = np.clip(candidate, 0.0, None)
        candidate /= float(candidate.sum())

        previous_ids = list(self.opponent_ids)
        previous_final = self.final_probabilities.copy()
        same_candidate = (
            self.mode in {"competence", "hybrid", "pfsp"}
            and previous_ids == ids
            and self.unconstrained_probabilities.shape == candidate.shape
            and np.allclose(
                self.unconstrained_probabilities,
                candidate,
                rtol=0.0,
                atol=1e-15,
            )
        )
        if same_candidate:
            final = previous_final
        elif (
            self.mode in {"competence", "hybrid", "pfsp"}
            and previous_ids == ids
            and previous_final.shape == candidate.shape
        ):
            final = self._apply_kl_constraint(previous_final, candidate)
        else:
            final = candidate
            self.candidate_distribution_kl = 0.0
            self.distribution_kl = 0.0
            self.kl_limited = False
        self.opponent_ids = ids
        self.nash_probabilities = nash
        self.competence_probabilities = competence
        self.amspbh_probabilities = amspbh
        self.pfsp_probabilities = pfsp
        self.unconstrained_probabilities = candidate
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
            "amspbh_probabilities": self.amspbh_probabilities.tolist(),
            "pfsp_probabilities": self.pfsp_probabilities.tolist(),
            "unconstrained_probabilities": (
                self.unconstrained_probabilities.tolist()
            ),
            "final_probabilities": self.final_probabilities.tolist(),
            "candidate_distribution_kl": self.candidate_distribution_kl,
            "distribution_kl": self.distribution_kl,
            "kl_limited": self.kl_limited,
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
            saved_amspbh = state.get("amspbh_probabilities")
            self.amspbh_probabilities = (
                np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
                if saved_amspbh is None
                else self._normalize_nash(ids, saved_amspbh)
            )
            saved_pfsp = state.get("pfsp_probabilities")
            self.pfsp_probabilities = (
                np.full(len(ids), 1.0 / len(ids), dtype=np.float64)
                if not saved_pfsp else self._normalize_nash(ids, saved_pfsp)
            )
            self.final_probabilities = self._normalize_nash(
                ids, state.get("final_probabilities", [])
            )
            unconstrained = state.get("unconstrained_probabilities")
            self.unconstrained_probabilities = (
                self.final_probabilities.copy()
                if unconstrained is None
                else self._normalize_nash(ids, unconstrained)
            )
        self.candidate_distribution_kl = float(
            state.get("candidate_distribution_kl", 0.0)
        )
        self.distribution_kl = float(state.get("distribution_kl", 0.0))
        self.kl_limited = bool(state.get("kl_limited", False))
        self.rho = float(state.get("rho", 0.0))
        generator_state = state.get("generator_state")
        if generator_state is not None:
            self._generator.set_state(torch.as_tensor(generator_state, dtype=torch.uint8))
