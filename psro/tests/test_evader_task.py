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


@pytest.mark.parametrize("active,exists,expected", [
    ([True, False], [True, True], True),
    ([False, True], [True, True], True),
    ([False, False], [True, True], False),
    ([True, False], [True, False], False),
])
def test_captured_evaders_remain_reset_obstacles(active, exists, expected):
    positions = torch.tensor([[[0., 0., 0.], [.2, 0., 0.]]])
    result = active_evaders_too_close(
        positions, torch.tensor([active]), .3, exists=torch.tensor([exists])
    )
    assert result.item() == expected


def test_separation_reward_includes_captured_obstacles():
    # Execute the inline production separation block without Isaac startup.
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).parents[1] / "envs" / "psro_swarm_interception.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "PSROSwarmInterceptionEnv")
    reward = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_get_rewards")
    block = next(n for n in reward.body if isinstance(n, ast.If)
                 and "evader_separation_penalty_weight" in ast.unparse(n.test))
    exists = torch.tensor([[True, True, False], [True, True, False]])
    active = torch.tensor([[True, False, False], [False, True, False]])
    env = SimpleNamespace(
        E=3, device="cpu",
        enemy_pos=torch.tensor([[[0., 0., 0.], [.2, 0., 0.], [0., 0., 0.]]] * 2),
        cfg=SimpleNamespace(evader_separation_penalty_weight=.8, evader_min_separation=.8),
    )
    components = {}
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"),
         {"self": env, "torch": torch, "active": active, "exists": exists,
          "components": components})
    torch.testing.assert_close(components["separation_penalty"],
                               torch.tensor([[-.48, 0., 0.], [0., -.48, 0.]]))
