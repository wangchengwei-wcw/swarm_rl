"""Exercise the inline reward block on CPU without loading Isaac Sim."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace, MethodType

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]


def inline_penalty():
    path = "envs/swarm_interception.py"
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SwarmInterceptionEnv")
    reward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_rewards")
    # Extract the weight + validation and initialization + calculation directly
    # from production; keep tests independent of the remaining simulator state.
    statements = []
    for i, node in enumerate(reward.body):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in (
                "fov_lost_penalty_weight", "fov_lost_penalty_each"
            ) for t in node.targets
        ):
            statements.extend(reward.body[i:i + 2])
    fn = ast.parse("def penalty(self):\n    N, M = self.fr_pos.shape[:2]\n    E = self.E\n    dev, dtype = self.fr_pos.device, self.fr_pos.dtype\n").body[0]
    fn.body.extend(statements)
    fn.body.append(ast.Return(value=ast.Name(id="fov_lost_penalty_each", ctx=ast.Load())))
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), namespace)
    return namespace["penalty"]


@pytest.fixture
def env():
    e = SimpleNamespace(
        cfg=SimpleNamespace(fov_lost_penalty_weight=0.5), step_dt=0.02, E=2,
        fr_pos=torch.zeros(2, 3, 3),
        friend_enabled=torch.ones(2, 3, dtype=torch.bool),
        friend_frozen=torch.zeros(2, 3, dtype=torch.bool),
        _enemy_exists_mask=torch.ones(2, 2, dtype=torch.bool),
        enemy_frozen=torch.zeros(2, 2, dtype=torch.bool),
        visibility=torch.zeros(2, 3, 2, dtype=torch.bool),
    )
    e._gimbal_enemy_visible_mask = lambda: e.visibility
    e._compute_fov_lost_penalty = MethodType(inline_penalty(), e)
    return e


def test_visibility_is_individual_and_ignores_inactive_targets(env):
    env.visibility[0, 0, 0] = True
    env.visibility[0, 1, 1] = True
    env.enemy_frozen[0, 1] = True
    env._enemy_exists_mask[1] = False
    torch.testing.assert_close(env._compute_fov_lost_penalty(),
                               torch.tensor([[0., .01, .01], [0., 0., 0.]]))


def test_frozen_disabled_and_completed_agents_are_exempt(env):
    env.friend_frozen[0, 0] = True
    env.friend_enabled[0, 1] = False
    env.enemy_frozen[1] = True
    torch.testing.assert_close(env._compute_fov_lost_penalty(),
                               torch.tensor([[0., 0., .01], [0., 0., 0.]]))


def test_psro_safety_takeovers_are_exempt(env):
    env._pursuer_overshoot_hover = torch.tensor([True, False])
    env._pursuer_height_hover = torch.tensor([[False] * 3, [False, True, False]])
    torch.testing.assert_close(env._compute_fov_lost_penalty(),
                               torch.tensor([[0., 0., 0.], [.01, 0., .01]]))


def test_cost_scales_with_reward_step_and_can_be_disabled(env):
    first = env._compute_fov_lost_penalty()
    env.step_dt *= 2
    torch.testing.assert_close(env._compute_fov_lost_penalty(), 2 * first)
    env.cfg.fov_lost_penalty_weight = 0
    assert not env._compute_fov_lost_penalty().any()
    env.cfg.fov_lost_penalty_weight = .5
    env.E = 0
    assert not env._compute_fov_lost_penalty().any()


@pytest.mark.parametrize("weight", [-1., float("nan"), float("inf")])
def test_invalid_weights_rejected(env, weight):
    env.cfg.fov_lost_penalty_weight = weight
    with pytest.raises(ValueError, match="fov_lost_penalty_weight"):
        env._compute_fov_lost_penalty()
