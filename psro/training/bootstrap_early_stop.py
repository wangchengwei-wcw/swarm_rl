from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class SuccessRateEarlyStop:
    """Stop when raw success rate and minimum training steps both qualify."""

    threshold: float
    min_training_steps: int = 0

    def observe(self, timestep: int, success_rate: float | None) -> bool:
        if success_rate is None or not math.isfinite(float(success_rate)):
            return False
        if int(timestep) < int(self.min_training_steps):
            return False
        return float(success_rate) >= float(self.threshold)
