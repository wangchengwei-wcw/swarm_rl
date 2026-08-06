from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def _normalize_strategy(strategy: np.ndarray, tolerance: float) -> np.ndarray:
    strategy = np.asarray(strategy, dtype=np.float64)
    if not np.isfinite(strategy).all():
        raise RuntimeError("Nash solver produced non-finite probabilities")
    if np.any(strategy < -tolerance):
        raise RuntimeError(f"Nash solver produced negative probabilities: {strategy}")
    strategy = np.clip(strategy, 0.0, None)
    total = float(strategy.sum())
    if total <= tolerance:
        raise RuntimeError("Nash solver produced a zero-mass strategy")
    strategy /= total
    if not np.isclose(strategy.sum(), 1.0, atol=tolerance, rtol=0.0):
        raise RuntimeError("Nash strategy normalization failed")
    return strategy


def solve_zero_sum_nash(
    payoff_matrix: np.ndarray,
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve a finite two-player zero-sum game with pursuer row payoffs."""
    matrix = np.asarray(payoff_matrix, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError(f"payoff_matrix must be a non-empty 2-D array, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("payoff_matrix must be complete and finite")

    num_pursuers, num_evaders = matrix.shape

    # max v: M.T @ sigma_p >= v
    pursuer_objective = np.zeros(num_pursuers + 1, dtype=np.float64)
    pursuer_objective[-1] = -1.0
    pursuer_ub = np.hstack((-matrix.T, np.ones((num_evaders, 1))))
    pursuer_result = linprog(
        c=pursuer_objective,
        A_ub=pursuer_ub,
        b_ub=np.zeros(num_evaders),
        A_eq=np.asarray([[1.0] * num_pursuers + [0.0]]),
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, 1.0)] * num_pursuers + [(None, None)],
        method="highs",
    )
    if not pursuer_result.success:
        raise RuntimeError(f"Pursuer Nash LP failed: {pursuer_result.message}")

    # min w: M @ sigma_e <= w
    evader_objective = np.zeros(num_evaders + 1, dtype=np.float64)
    evader_objective[-1] = 1.0
    evader_ub = np.hstack((matrix, -np.ones((num_pursuers, 1))))
    evader_result = linprog(
        c=evader_objective,
        A_ub=evader_ub,
        b_ub=np.zeros(num_pursuers),
        A_eq=np.asarray([[1.0] * num_evaders + [0.0]]),
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, 1.0)] * num_evaders + [(None, None)],
        method="highs",
    )
    if not evader_result.success:
        raise RuntimeError(f"Evader Nash LP failed: {evader_result.message}")

    pursuer_strategy = _normalize_strategy(pursuer_result.x[:-1], tolerance)
    evader_strategy = _normalize_strategy(evader_result.x[:-1], tolerance)
    pursuer_value = float(np.min(matrix.T @ pursuer_strategy))
    evader_value = float(np.max(matrix @ evader_strategy))
    if not np.isclose(pursuer_value, evader_value, atol=max(tolerance, 1e-7), rtol=0.0):
        raise RuntimeError(
            "Primal/dual game values disagree: "
            f"pursuer={pursuer_value}, evader={evader_value}"
        )
    return pursuer_strategy, evader_strategy, 0.5 * (pursuer_value + evader_value)
