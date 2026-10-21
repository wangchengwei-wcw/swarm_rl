from __future__ import annotations

import math
import warnings
from copy import deepcopy
from typing import Mapping, Sequence


class CompetenceTracker:
    """Track EMA competence and score opponents with G * (1 + a * L) + λF * R.

    G is a Gaussian competence region; L and R are positive/negative EMA
    changes over ``trend_window`` evaluation intervals, normalized by
    fixed scales and clipped to [0, 1]. History needs W+1 observations.
    ``target_competence`` remains a diagnostic threshold, not a score term.
    All curriculum defaults live here; the manager can override them from
    opponent_sampling.competence using the constructor parameter names.
    """

    VERSION = 1

    def __init__(
        self,
        *,
        target_competence: float = 0.8,
        ema_beta: float = 0.85,
        trend_window: int = 3,
        forgetting_weight: float = 0.5,
        neutral_competence: float | None = None,
        region_center: float = 0.5,
        region_width: float = 0.2,
        progress_weight: float = 1.0,
        progress_scale: float = 0.1,
        forgetting_scale: float = 0.1,
    ) -> None:
        self.target_competence = float(target_competence)
        self.ema_beta = float(ema_beta)
        self.trend_window = int(trend_window)
        self.forgetting_weight = float(forgetting_weight)
        self.region_center = float(region_center)
        self.region_width = float(region_width)
        self.progress_weight = float(progress_weight)
        self.progress_scale = float(progress_scale)
        self.forgetting_scale = float(forgetting_scale)
        if not 0.0 <= self.region_center <= 1.0:
            raise ValueError("region_center must be in [0, 1]")
        for name in ("region_width", "progress_scale", "forgetting_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("progress_weight", "forgetting_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.neutral_competence = float(
            self.target_competence
            if neutral_competence is None
            else neutral_competence
        )
        if not 0.0 <= self.target_competence <= 1.0:
            raise ValueError("target_competence must be in [0, 1]")
        if not 0.0 <= self.ema_beta < 1.0:
            raise ValueError("ema_beta must be in [0, 1)")
        if self.trend_window < 1:
            raise ValueError("trend_window must be positive")
        if self.forgetting_weight < 0.0:
            raise ValueError("forgetting_weight must be non-negative")
        if not 0.0 <= self.neutral_competence <= 1.0:
            raise ValueError("neutral_competence must be in [0, 1]")
        self._records: dict[str, dict] = {}

    def _ensure(self, opponent_id: str) -> dict:
        return self._records.setdefault(
            str(opponent_id),
            {
                "raw_competence": None,
                "ema_competence": None,
                "history": [],
            },
        )

    def ensure_opponents(self, opponent_ids: Sequence[str]) -> None:
        for opponent_id in opponent_ids:
            self._ensure(opponent_id)

    def update(
        self,
        opponent_ids: Sequence[str],
        raw_competence: Mapping[str, float],
    ) -> None:
        self.ensure_opponents(opponent_ids)
        for opponent_id in opponent_ids:
            record = self._records[opponent_id]
            value = raw_competence.get(opponent_id)
            valid = value is not None and math.isfinite(float(value))
            if valid:
                value = min(max(float(value), 0.0), 1.0)
            elif record["raw_competence"] is not None:
                warnings.warn(
                    f"Invalid competence for {opponent_id}; reusing its last "
                    "valid value",
                    RuntimeWarning,
                    stacklevel=2,
                )
                value = float(record["raw_competence"])
            else:
                warnings.warn(
                    f"Invalid competence for {opponent_id} with no history; "
                    f"using neutral value {self.neutral_competence}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                value = self.neutral_competence

            previous = record["ema_competence"]
            ema = (
                value
                if previous is None
                else self.ema_beta * float(previous)
                + (1.0 - self.ema_beta) * value
            )
            record["raw_competence"] = value
            record["ema_competence"] = ema
            record["history"].append(ema)

    def get_details(self, opponent_ids: Sequence[str]) -> dict[str, dict[str, float]]:
        self.ensure_opponents(opponent_ids)
        details = {}
        for opponent_id in opponent_ids:
            record = self._records[opponent_id]
            raw = record["raw_competence"]
            ema = record["ema_competence"]
            if raw is None:
                raw = self.neutral_competence
            if ema is None:
                ema = self.neutral_competence
            history = record["history"]
            learning_progress = 0.0
            forgetting = 0.0
            if len(history) > self.trend_window:
                previous = float(history[-self.trend_window - 1])
                learning_progress = max(0.0, float(ema) - previous)
                forgetting = max(0.0, previous - float(ema))
            region = math.exp(
                -0.5 * ((float(ema) - self.region_center) / self.region_width) ** 2
            )
            progress_normalized = min(1.0, learning_progress / self.progress_scale)
            forgetting_normalized = min(1.0, forgetting / self.forgetting_scale)
            # S_j = G_j + a * G_j * L_j + lambda_F * R_j
            # progress_term = region * self.progress_weight * progress_normalized
            # forgetting_term = self.forgetting_weight * forgetting_normalized
 
            # S_j = G_j + a * L_j + lambda_F * R_j
            # progress_term =  self.progress_weight * progress_normalized
            # forgetting_term = self.forgetting_weight * forgetting_normalized

            # S_j = G_j + a * G_j * L_j + lambda_F * G_j * R_j
            progress_term = region * self.progress_weight * progress_normalized
            forgetting_term = region * self.forgetting_weight * forgetting_normalized

            deficit = max(0.0, self.target_competence - float(ema))
            details[opponent_id] = {
                "raw_competence": float(raw),
                "ema_competence": float(ema),
                "deficit": deficit,
                "forgetting": forgetting,
                "learning_progress": learning_progress,
                "competence_region": region,
                "learning_progress_normalized": progress_normalized,
                "forgetting_normalized": forgetting_normalized,
                "progress_term": progress_term,
                "forgetting_term": forgetting_term,
                "priority_score": region + progress_term + forgetting_term,
            }
        return details

    def get_scores(self, opponent_ids: Sequence[str]) -> dict[str, float]:
        return {
            opponent_id: values["priority_score"]
            for opponent_id, values in self.get_details(opponent_ids).items()
        }

    def state_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "config": {
                "target_competence": self.target_competence,
                "ema_beta": self.ema_beta,
                "trend_window": self.trend_window,
                "forgetting_weight": self.forgetting_weight,
                "neutral_competence": self.neutral_competence,
                "region_center": self.region_center,
                "region_width": self.region_width,
                "progress_weight": self.progress_weight,
                "progress_scale": self.progress_scale,
                "forgetting_scale": self.forgetting_scale,
            },
            "records": deepcopy(self._records),
        }

    def load_state_dict(self, state: Mapping) -> None:
        if int(state.get("version", -1)) != self.VERSION:
            raise ValueError(
                f"Unsupported competence tracker version: {state.get('version')}"
            )
        records = state.get("records", {})
        if not isinstance(records, Mapping):
            raise ValueError("Competence tracker records must be a mapping")
        self._records = deepcopy(dict(records))
