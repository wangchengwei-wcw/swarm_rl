from __future__ import annotations

import math


def rho_at_progress(
    progress: float,
    *,
    schedule: str,
    initial: float,
    final: float,
) -> float:
    """Return the competence-mixture weight at normalized training progress."""
    progress = min(max(float(progress), 0.0), 1.0)
    initial = float(initial)
    final = float(final)
    if not 0.0 <= initial <= 1.0 or not 0.0 <= final <= 1.0:
        raise ValueError("rho_initial and rho_final must be in [0, 1]")
    schedule = str(schedule).lower()
    if schedule == "constant":
        return initial
    if schedule == "linear":
        return initial + (final - initial) * progress
    if schedule == "cosine":
        blend = 0.5 * (1.0 + math.cos(math.pi * progress))
        return final + (initial - final) * blend
    raise ValueError("rho_schedule must be constant, linear or cosine")
