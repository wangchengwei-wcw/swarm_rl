"""CPU regression tests of the actual environment methods, without Isaac startup.

Load the class AST to avoid importing simulator extensions. Only construction
and simulator services are replaced; integration/reset/capture execute source.
"""
from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def env():
    path = Path(__file__).parents[1] / "envs" / "psro_swarm_interception.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "PSROSwarmInterceptionEnv")
    cls.bases = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    namespace = {"torch": torch}
    base_path = path.parents[2] / "envs" / "swarm_interception.py"
    base_tree = ast.parse(base_path.read_text())
    base_cls = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
                    and n.name == "SwarmInterceptionEnv")
    base_method = next(n for n in base_cls.body if isinstance(n, ast.FunctionDef)
                       and n.name == "_advance_enemy_dynamics")
    exec(compile(ast.Module(body=[base_method], type_ignores=[]),
                 str(base_path), "exec"), namespace)
    namespace["SwarmInterceptionEnv"] = SimpleNamespace(
        _advance_enemy_dynamics=namespace["_advance_enemy_dynamics"])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    instance = object.__new__(namespace[cls.name])
    instance._friendly_model = "axis"
    instance.device = "cpu"
    instance.num_envs = 2
    instance.E = 2
    instance.cfg = SimpleNamespace(
        enemy_policy_mode="external", baseline_apf_kinematic_dynamics=False,
        a_max=2.0, enemy_heading_tracking_gain=2.0, yaw_rate_max=1.0,
    )
    instance.terrain = SimpleNamespace(env_origins=torch.zeros(2, 3))
    instance.enemy_rigid_objects = None
    instance.evader_controller = None
    for name in (
        "enemy_pos", "enemy_vel", "enemy_capture_pos", "_enemy_ang_vel_w",
        "_enemy_p_desired", "_enemy_velocity_command", "_enemy_v_desired",
        "_enemy_acceleration_desired", "_enemy_thrust_desired",
        "_enemy_torque_desired", "_enemy_tracking_error",
    ):
        setattr(instance, name, torch.zeros(2, 2, 3))
    instance.enemy_pos[..., 2] = 1.0
    instance._enemy_p_desired.copy_(instance.enemy_pos)
    instance._enemy_quat_w = torch.zeros(2, 2, 4)
    instance._enemy_quat_w[..., 0] = 1.0
    for name in ("_enemy_heading", "_enemy_yaw_desired", "_enemy_yaw_rate_desired"):
        setattr(instance, name, torch.zeros(2, 2))
    for name in ("enemy_frozen", "_newly_frozen_enemy", "_enemy_dynamics_failure"):
        setattr(instance, name, torch.zeros(2, 2, dtype=torch.bool))
    instance._enemy_exists_mask = torch.ones(2, 2, dtype=torch.bool)
    instance._enemy_control_counter = torch.zeros(2, dtype=torch.long)
    instance._enemy_thrust_buffer = deque([torch.ones(2, 2, 3)])
    instance._enemy_torque_buffer = deque([torch.ones(2, 2, 3)])
    instance._goal_e = torch.ones(2, 3) * 5
    instance._enemy_height_limits = lambda: (0.6, 1.4, 0.7, 1.3)
    instance._clip_enemy_velocity = lambda velocity: velocity.clamp(-2.0, 2.0)
    instance._wrap_pi = lambda angle: (angle + torch.pi) % (2 * torch.pi) - torch.pi
    instance._refresh_enemy_cache = Mock()
    instance._update_enemy_controller = Mock(side_effect=AssertionError("PhysX called"))
    return instance


def test_axis_setup_and_sync_do_not_access_physics(env):
    env._setup_enemy_physics_assets()
    assert env.enemy_rigid_objects is None
    assert env.cfg.enemy_render_as_sphere
    env._sync_enemy_state_from_sim()
    env.enemy_vel[..., 1] = 1.0
    env._write_kinematic_enemy_state_to_sim()
    torch.testing.assert_close(env._enemy_heading, torch.full((2, 2), torch.pi / 2))


@pytest.mark.parametrize("mode", ["external", "pool", "apf"])
def test_axis_velocity_integration_and_frozen_targets(env, mode):
    env.cfg.enemy_policy_mode = mode
    env._enemy_velocity_command[..., 0] = 2.0
    env.enemy_frozen[0, 1] = True
    env.enemy_capture_pos[0, 1] = torch.tensor([3.0, 4.0, 1.0])
    env._advance_enemy_dynamics(env.enemy_pos.clone(), env.enemy_vel,
                                env.enemy_frozen, 0.1)
    torch.testing.assert_close(env.enemy_vel[1, 0], torch.tensor([0.2, 0., 0.]))
    torch.testing.assert_close(env.enemy_pos[1, 0], torch.tensor([0.01, 0., 1.]))
    torch.testing.assert_close(env.enemy_pos[0, 1], env.enemy_capture_pos[0, 1])
    assert not env.enemy_vel[0, 1].any()
    env._update_enemy_controller.assert_not_called()


def test_axis_partial_reset_without_controller_or_assets(env):
    before = env.enemy_pos[1].clone()
    env._enemy_exists_mask[0, 1] = False
    env._reset_enemy_dynamics(torch.tensor([0]))
    torch.testing.assert_close(env.enemy_pos[1], before)
    assert env.enemy_pos[0, 1, 2] == -10
    assert not env.enemy_vel[0].any()
    assert not env._enemy_thrust_buffer[0][0].any()
    assert env._enemy_thrust_buffer[0][1].all()


def test_axis_capture_clears_motion_and_delayed_forces(env):
    env._newly_frozen_enemy[0, 0] = True
    env.enemy_capture_pos[0, 0] = torch.tensor([2., 3., 1.])
    env.enemy_vel.fill_(1)
    env._freeze_newly_captured_enemies()
    torch.testing.assert_close(env.enemy_pos[0, 0], env.enemy_capture_pos[0, 0])
    assert not env.enemy_vel[0, 0].any()
    assert env.enemy_vel[1].all()
    assert not env._enemy_torque_buffer[0][0, 0].any()


def test_drone_reset_keeps_physics_writes(env):
    env._friendly_model = "drone"
    env.enemy_rigid_objects = Mock()
    env.evader_controller = Mock()
    env._reset_enemy_dynamics(torch.tensor([0]))
    env.enemy_rigid_objects.write_object_state_to_sim.assert_called_once()
    env.enemy_rigid_objects.set_external_force_and_torque.assert_called_once()
    env.evader_controller.reset.assert_called_once()


def test_axis_baseline_apf_uses_parent_kinematics(env):
    env.cfg.enemy_policy_mode = "apf"
    env.cfg.baseline_apf_kinematic_dynamics = True
    velocity = torch.zeros_like(env.enemy_vel)
    velocity[..., 0] = 1.0
    env._advance_enemy_dynamics(env.enemy_pos.clone(), velocity,
                                env.enemy_frozen, 0.1)
    torch.testing.assert_close(env.enemy_pos[..., 0], torch.full((2, 2), 0.1))
    torch.testing.assert_close(env.enemy_vel, velocity)
    env._update_enemy_controller.assert_not_called()


@pytest.mark.parametrize("height,direction", [(1.3, 1.0), (0.7, -1.0)])
def test_axis_height_does_not_clip_position_or_brake_velocity(env, height, direction):
    env._enemy_p_desired[..., 2] = height
    env._enemy_velocity_command[..., 2] = direction * 2.0
    env._advance_enemy_dynamics(env.enemy_pos.clone(), env.enemy_vel,
                                env.enemy_frozen, 0.1)
    torch.testing.assert_close(env.enemy_pos[..., 2], torch.full((2, 2), height + direction * .01))
    torch.testing.assert_close(env.enemy_vel[..., 2], torch.full((2, 2), direction * .2))
