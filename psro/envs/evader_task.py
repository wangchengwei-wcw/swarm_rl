from __future__ import annotations

import torch


def active_evaders_too_close(
    positions: torch.Tensor,
    active: torch.Tensor,
    threshold: float,
    exists: torch.Tensor | None = None,
) -> torch.Tensor:
    """Detect close existing pairs with at least one active evader.

    Frozen evaders remain obstacles when ``exists`` is provided. With no
    existence mask, retain the active-pairs-only behavior.
    """
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [N, E, 3]")
    if active.shape != positions.shape[:2]:
        raise ValueError("active must have shape [N, E]")
    if exists is None:
        exists = active
    if exists.shape != active.shape:
        raise ValueError("exists must have shape [N, E]")
    if float(threshold) <= 0.0:
        raise ValueError("evader collision threshold must be positive")
    if positions.shape[1] <= 1:
        return torch.zeros(
            positions.shape[0], device=positions.device, dtype=torch.bool
        )

    distance = torch.linalg.norm(
        positions.unsqueeze(2) - positions.unsqueeze(1), dim=-1
    )
    pair_active = (
        exists.unsqueeze(2) & exists.unsqueeze(1)
        & (active.unsqueeze(2) | active.unsqueeze(1))
    )
    upper_triangle = torch.triu(
        torch.ones(
            positions.shape[1],
            positions.shape[1],
            device=positions.device,
            dtype=torch.bool,
        ),
        diagonal=1,
    ).unsqueeze(0)
    return (pair_active & upper_triangle & (distance < float(threshold))).any(
        dim=(1, 2)
    )


def team_breach_reward(
    goal_reached: torch.Tensor,
    participants: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """Broadcast an any-evader breach reward to every episode participant."""
    if goal_reached.shape != participants.shape:
        raise ValueError("goal_reached and participants must have shape [N, E]")
    team_breached = goal_reached.any(dim=1, keepdim=True)
    return (
        float(weight)
        * team_breached.to(dtype=torch.float32)
        * participants.to(dtype=torch.float32)
    )
