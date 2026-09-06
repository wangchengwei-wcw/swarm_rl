from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from psro.envs.evader_task import active_evaders_too_close, team_breach_reward


def test_evader_collision_uses_only_active_pairs():
    positions = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [2.0, 0.0, 0.0]],
        ]
    )
    active = torch.tensor(
        [[True, True, True], [True, False, True]], dtype=torch.bool
    )

    too_close = active_evaders_too_close(positions, active, threshold=0.3)

    assert too_close.tolist() == [True, False]


def test_team_breach_reward_is_broadcast_to_all_episode_evaders():
    goal_reached = torch.tensor(
        [[False, True, False], [False, False, False]], dtype=torch.bool
    )
    participants = torch.tensor(
        [[True, True, True], [True, True, True]], dtype=torch.bool
    )

    reward = team_breach_reward(goal_reached, participants, weight=20.0)

    torch.testing.assert_close(
        reward,
        torch.tensor([[20.0, 20.0, 20.0], [0.0, 0.0, 0.0]]),
    )
