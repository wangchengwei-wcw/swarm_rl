"""PSRO-specific interception environment.

Data flow for each target:

1. APF or PPO produces a desired 3-D velocity.
2. The command is speed-limited without altitude-based braking.
3. A bounded acceleration integrates the desired position and velocity.
4. With friendly_model="axis", the integrated state is the actual target state.
   With "drone", an independent ``Controller`` converts it into thrust/torque,
   and observations and rewards read the actual pose back from PhysX.

Axis mode uses visual-only targets, without DJI mass, inertia or colliders.
Baseline APF retains its original kinematic update in either mode.

Isaac Lab requires ``_get_observations``, ``_get_rewards`` and ``_get_dones``
as environment callbacks. Public ``get_evader_*`` methods are read-only accessors
used by the separate evader PPO trainer; they do not calculate the values again.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import (
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
)
from isaaclab.utils import configclass

from config import agents
from envs.swarm_interception import SwarmInterceptionCfg, SwarmInterceptionEnv
from psro.envs.evader_task import active_evaders_too_close, team_breach_reward
from psro.policies.evader_router import EvaderPolicyRouter
from utils.controller import Controller


@configclass
class PSROSwarmInterceptionCfg(SwarmInterceptionCfg):
    """Configuration added only for learned-target and PSRO experiments."""

    # -------------------- 模型 / 队伍规模 --------------------
    friendly_model: str = "axis"  # axis：纯运动学；drone：物理无人机
    friendly_size: int = 3
    enemy_size: int = 3
    enemy_min_num: int = 3
    enemy_max_num: int = 3

    # -------------------- 目标动力学 / 速度限制 --------------------
    # Target motion parameters belong to the PSRO environment. The inherited
    # v_max_xy/v_max_z fields continue to limit pursuer motion only.
    # E0(APF) uses the inherited SwarmInterceptionCfg.enemy_speed field.
    enemy_v_max_xy: float = 2.1
    enemy_v_max_z: float = 2.0
    # False：APF 与学习式目标统一使用受限后端；True：APF 使用旧运动学路径。
    baseline_apf_kinematic_dynamics: bool = False
    enemy_flight_z_min: float = 0.6
    enemy_flight_z_max: float = 1.4
    enemy_height_control_margin: float = 0.1
    enemy_max_tilt_deg: float = 80.0
    enemy_heading_tracking_gain: float = 2.0
    enemy_rigid_body_collision: bool = False

    # -------------------- 策略来源 / 对手采样 --------------------
    enemy_policy_mode: str = "apf"
    # Select which side owns recoverable failure terminations. Evaluation and
    # playback keep the complete task termination rules.
    psro_training_role: str = "evaluation"  # evaluation | pursuer | evader
    enemy_policy_pool_path: Optional[str] = None
    enemy_policy_strategy_ids: Optional[list[str]] = None
    enemy_policy_probabilities: Optional[list[float]] = None
    enemy_policy_seed: Optional[int] = None  # 入口可传入派生采样 seed；None 跟随本次环境 seed
    enemy_policy_deterministic: bool = True

    # -------------------- 安全接管 / 突破与重置判定 --------------------
    pursuer_hover_after_overshoot: bool = False
    pursuer_hover_on_abnormal_height: bool = False
    enemy_goal_include_target_radius: bool = True     # Treat the PhysX target sphere touching the XY goal circle as a breach.
    enemy_collision_reset_threshold: float = 0.20

    # -------------------- 目标感知 / 观测 --------------------
    enemy_sensor_range: float = 40.0
    enemy_sensor_fov_deg: float = 360.0
    enemy_obs_k_pursuers: int = 3
    enemy_obs_k_teammates: int = 2
    # -------------------- 可视化 --------------------
    enemy_render_as_sphere: bool = False     # Disable the inherited debug marker: the PhysX target asset is already a sphere.
    enemy_sphere_color: tuple[float, float, float] = (1.0, 0.15, 0.1)

    # -------------------- Evader 奖励 / 避障距离 --------------------
    # Dense rewards train an evader oracle; PSRO payoffs remain terminal outcomes.
    evader_progress_reward_weight: float = 2.0
    evader_breach_reward_weight: float = 20.0
    evader_capture_penalty_weight: float = 20.0
    evader_survival_reward_weight: float = 0.0008
    evader_turn_smoothness_weight: float = 0.01
    evader_separation_penalty_weight: float = 0.8
    evader_min_separation: float = 0.8
    evader_height_boundary_penalty_weight: float = 1.0  # 每秒高度代价；0 关闭
    evader_height_boundary_margin: float = 0.15  # 高度缓冲距离（米）
    evader_horizontal_boundary_penalty_weight: float = 1.0  # 每秒水平代价；0 关闭
    evader_horizontal_boundary_margin: float = 0.30  # 水平缓冲距离（米）


class PSROSwarmInterceptionEnv(SwarmInterceptionEnv):
    """Kinematic or PhysX targets controlled by APF or a PSRO velocity policy."""

    cfg: PSROSwarmInterceptionCfg
    EVADER_REWARD_COMPONENT_NAMES = (
        "progress",
        "breach",
        "capture_penalty",
        "survival",
        "action_smoothness_penalty",
        "separation_penalty",
        "height_boundary_penalty",
        "horizontal_boundary_penalty",
        "total",
    )

    # ------------------------------------------------------------------
    # Construction and simulator assets
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_psro_training_role(cfg: PSROSwarmInterceptionCfg) -> None:
        role = str(cfg.psro_training_role).lower()
        if role not in {"evaluation", "pursuer", "evader"}:
            raise ValueError(
                "psro_training_role must be evaluation, pursuer or evader; "
                f"got {cfg.psro_training_role!r}"
            )
        cfg.psro_training_role = role

    def __init__(
        self,
        cfg: PSROSwarmInterceptionCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        # Fail fast before simulator assets and large CUDA buffers are created.
        self._validate_enemy_speed_settings(cfg)
        self._validate_psro_training_role(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        shape = (self.num_envs, self.E)
        action_shape = (*shape, 3)
        vector_shape = (*shape, 3)
        # The sphere looks yaw-symmetric, but its rigid-body controller and
        # sensor FOV still need an actual horizontal heading.
        self._enemy_heading = torch.zeros(
            shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._external_evader_velocity_actions = torch.zeros(
            action_shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._enemy_velocity_actions = torch.zeros_like(
            self._external_evader_velocity_actions
        )
        self._last_enemy_velocity_actions = torch.zeros_like(
            self._external_evader_velocity_actions
        )
        self._enemy_quat_w = torch.zeros(
            *shape, 4, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._enemy_quat_w[..., 0] = 1.0
        self._enemy_ang_vel_w = torch.zeros(
            vector_shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._enemy_p_desired = torch.zeros(
            vector_shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._enemy_velocity_command = torch.zeros_like(self._enemy_p_desired)
        self._enemy_v_desired = torch.zeros_like(self._enemy_p_desired)
        self._enemy_acceleration_desired = torch.zeros_like(
            self._enemy_p_desired
        )
        self._enemy_yaw_desired = torch.zeros(
            shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._enemy_yaw_rate_desired = torch.zeros_like(
            self._enemy_yaw_desired
        )
        self._enemy_thrust_desired = torch.zeros_like(self._enemy_p_desired)
        self._enemy_torque_desired = torch.zeros_like(self._enemy_p_desired)
        self._enemy_tracking_error = torch.zeros_like(self._enemy_p_desired)
        self._enemy_control_counter = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._evader_rewards = torch.zeros(
            shape, device=self.device, dtype=self.enemy_pos.dtype
        )
        self._evader_reward_components = {
            name: torch.zeros_like(self._evader_rewards)
            for name in self.EVADER_REWARD_COMPONENT_NAMES
        }
        self._enemy_dynamics_failure = torch.zeros(
            shape, device=self.device, dtype=torch.bool
        )
        self._enemy_recoverable_failure_ignored = torch.zeros(
            shape, device=self.device, dtype=torch.bool
        )
        self._evader_prev_goal_distance = torch.zeros_like(self._evader_rewards)
        self._evader_prev_position = self.enemy_pos.clone()
        self._evader_goal_reached_step = torch.zeros(
            shape, device=self.device, dtype=torch.bool
        )
        self._psro_last_outcomes: dict[str, torch.Tensor] = {}
        self._pursuer_overshoot_hover = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._pursuer_height_hover = torch.zeros(
            self.num_envs, self.M, device=self.device, dtype=torch.bool
        )
        self._pursuer_hover_position = torch.zeros_like(self.fr_pos)
        self._pursuer_hover_yaw = torch.zeros(
            self.num_envs,
            self.M,
            1,
            device=self.device,
            dtype=self.fr_pos.dtype,
        )

        self.evader_controller = None
        if self._friendly_model == "drone":
            self._initialize_enemy_physics_controller()
        delay_steps = max(
            int(math.ceil(float(self.cfg.torque_ctrl_delay_s) / self.physics_dt)),
            1,
        )
        self._enemy_thrust_buffer = deque(
            torch.zeros_like(self._enemy_p_desired) for _ in range(delay_steps)
        )
        self._enemy_torque_buffer = deque(
            torch.zeros_like(self._enemy_p_desired) for _ in range(delay_steps)
        )
        self._evader_policy_router = EvaderPolicyRouter(
            num_envs=self.num_envs,
            device=self.device,
            apf_velocity_fn=self._apf_policy_velocity,
            external_action_getter=self._get_external_evader_actions,
            seed=int(cfg.seed if cfg.enemy_policy_seed is None else cfg.enemy_policy_seed),
            deterministic=bool(cfg.enemy_policy_deterministic),
        )
        self._configure_evader_policy_router_from_cfg()
        self._enemy_height_limits()

    def _initialize_enemy_physics_controller(self) -> None:
        """Only the drone backend needs DJI mass, inertia and PhysX control."""
        target_mass = self.robot_masses["drone_0"]
        target_inertia = self.robot_inertias["drone_0"]
        all_ids = torch.arange(
            self.num_envs * self.E, device="cpu", dtype=torch.long
        )
        masses = torch.full(
            (self.num_envs, self.E, 1),
            float(target_mass.item()),
            device=self.device,
            dtype=self.enemy_pos.dtype,
        )
        inertias = target_inertia.view(1, 1, 9).expand(
            self.num_envs, self.E, 9
        ).clone()
        self.enemy_rigid_objects.root_physx_view.set_masses(
            self.enemy_rigid_objects.reshape_data_to_view(masses).cpu(),
            all_ids,
        )
        self.enemy_rigid_objects.root_physx_view.set_inertias(
            self.enemy_rigid_objects.reshape_data_to_view(inertias).cpu(),
            all_ids,
        )
        self.enemy_rigid_objects.data.default_mass.copy_(masses)
        self.enemy_rigid_objects.data.default_inertia.copy_(inertias)

        self.evader_controller = Controller(
            1 / float(self.cfg.control_freq),
            self.gravity,
            target_mass,
            target_inertia,
            self.num_envs * self.E,
        )

    @staticmethod
    def _validate_enemy_speed_settings(cfg: PSROSwarmInterceptionCfg) -> None:
        for name in ("enemy_speed", "enemy_v_max_xy", "enemy_v_max_z"):
            value = float(getattr(cfg, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{name} must be a finite positive target speed, got {value}"
                )

    def _setup_enemy_physics_assets(self) -> None:
        self.enemy_rigid_objects = None
        if self._friendly_model == "axis":
            # Reuse the parent's visual-only enemy markers; no physical spheres.
            self.cfg.enemy_render_as_sphere = True
            return
        enemy_count = int(
            self.cfg.enemy_size
            if self.cfg.enemy_size is not None
            else self.cfg.swarm_size
        )
        rigid_objects: dict[str, RigidObjectCfg] = {}
        for index in range(enemy_count):
            rigid_objects[f"enemy_{index}"] = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Enemy_{index}",
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 1.0)
                ),
                spawn=sim_utils.SphereCfg(
                    radius=float(self.cfg.hit_radius),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=False,
                    ),
                    mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        collision_enabled=bool(
                            self.cfg.enemy_rigid_body_collision
                        )
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=tuple(self.cfg.enemy_sphere_color)
                    ),
                ),
            )
        self.enemy_rigid_objects = RigidObjectCollection(
            RigidObjectCollectionCfg(rigid_objects=rigid_objects)
        )
        self.scene.rigid_object_collections[
            "physical_enemies"
        ] = self.enemy_rigid_objects

    # ------------------------------------------------------------------
    # Policy selection and external PPO interface
    # ------------------------------------------------------------------

    def _configure_evader_policy_router_from_cfg(self) -> None:
        """根据配置决定逃逸者由哪类策略控制，并提前完成 APF、外部动作接口或 PSRO 策略池的初始化"""
        mode = str(self.cfg.enemy_policy_mode).lower()
        if mode == "apf":
            self._evader_policy_router.configure_apf(
                {"enemy_motion_mode": str(self.cfg.enemy_motion_mode)}
            )
        elif mode == "external":
            self._evader_policy_router.configure_external()
        elif mode == "pool":
            if (
                not self.cfg.enemy_policy_pool_path
                or not self.cfg.enemy_policy_strategy_ids
                or self.cfg.enemy_policy_probabilities is None
            ):
                raise ValueError(
                    "enemy_policy_mode='pool' requires enemy_policy_pool_path, "
                    "enemy_policy_strategy_ids and enemy_policy_probabilities"
                )
            self._evader_policy_router.configure_from_pool(
                pool_path=self.cfg.enemy_policy_pool_path,
                strategy_ids=list(self.cfg.enemy_policy_strategy_ids),
                probabilities=list(self.cfg.enemy_policy_probabilities),
            )
        else:
            raise ValueError(
                f"Invalid enemy_policy_mode={mode!r}; expected apf, pool or external"
            )

    def set_external_evader_actions(self, actions: torch.Tensor) -> None:
        """Set normalized target velocity commands ``[vx, vy, vz]``."""
        actions = torch.as_tensor(
            actions, device=self.device, dtype=self.enemy_pos.dtype
        )
        expected = (self.num_envs, self.E, 3)
        if tuple(actions.shape) != expected:
            raise ValueError(
                f"Expected external evader actions with shape {expected}, "
                f"got {tuple(actions.shape)}"
            )
        self._external_evader_velocity_actions.copy_(
            actions.clamp(-1.0, 1.0)
        )

    @torch.no_grad()
    def get_apf_normalized_evader_actions(
        self, *, sync_state: bool = True
    ) -> torch.Tensor:
        """Return baseline APF commands in the network's normalized action space."""
        if sync_state:
            self._sync_friend_state_from_sim()
            self._sync_enemy_state_from_sim()
        velocity = self._compute_apf_enemy_velocity_step(
            self.enemy_pos, self.enemy_frozen
        )
        actions = self._velocity_to_normalized_action(velocity)
        active = self._enemy_exists_mask & (~self.enemy_frozen)
        return actions * active.unsqueeze(-1).to(actions.dtype)

    def _get_external_evader_actions(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self._external_evader_velocity_actions[env_ids]

    def _apf_policy_velocity(self, context: dict) -> torch.Tensor:
        velocity = self._compute_apf_enemy_velocity_step(
            context["all_enemy_pos"], context["all_enemy_frozen"]
        )
        return velocity[context["env_ids"]]

    # ------------------------------------------------------------------
    # Command conversion and PhysX state synchronization
    # ------------------------------------------------------------------

    def _uses_baseline_apf_dynamics(self) -> bool:
        return bool(self.cfg.baseline_apf_kinematic_dynamics) and (
            str(self.cfg.enemy_policy_mode).lower() == "apf"
        )

    def _target_ctrl_ids(self, env_ids: torch.Tensor) -> torch.Tensor:
        env_ids = torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        )
        offsets = (
            torch.arange(self.E, device=self.device, dtype=torch.long)
            * self.num_envs
        )
        return (offsets[:, None] + env_ids[None, :]).reshape(-1)

    def _sync_enemy_state_from_sim(self) -> None:
        if not hasattr(self, "_enemy_quat_w"):
            return
        if self._friendly_model == "axis" or self._uses_baseline_apf_dynamics():
            return
        state = self.enemy_rigid_objects.data.object_state_w
        self.enemy_pos.copy_(state[..., :3])
        self.enemy_vel.copy_(state[..., 7:10])
        self._enemy_quat_w.copy_(state[..., 3:7])
        self._enemy_ang_vel_w.copy_(state[..., 10:13])
        forward = self._quat_rotate(
            self._enemy_quat_w,
            torch.tensor(
                [1.0, 0.0, 0.0],
                device=self.device,
                dtype=self.enemy_pos.dtype,
            ),
        )
        self._enemy_heading.copy_(
            self._wrap_pi(torch.atan2(forward[..., 1], forward[..., 0]))
        )
        frozen = self.enemy_frozen | (~self._enemy_exists_mask)
        self.enemy_vel.copy_(
            torch.where(
                frozen.unsqueeze(-1),
                torch.zeros_like(self.enemy_vel),
                self.enemy_vel,
            )
        )

    def _enemy_height_limits(self) -> tuple[float, float, float, float]:
        """Return hard and controller altitude limits relative to env origin.

        The hard upper limit is tied to the pursuer ``_get_dones`` altitude
        band. Subtracting ``friend_z_margin_above_enemy`` prevents targets from
        dynamically raising that pursuer limit.
        """
        hard_min = float(self.cfg.enemy_flight_z_min)
        pursuer_upper = float(self.cfg.friend_cyl_z_band_high) - float(
            getattr(self.cfg, "friend_z_margin_above_enemy", 0.1)
        )
        hard_max = min(float(self.cfg.enemy_flight_z_max), pursuer_upper)
        if hard_max <= hard_min:
            raise ValueError(
                "Invalid target altitude range: enemy_flight_z_min must be "
                "below min(enemy_flight_z_max, friend_cyl_z_band_high - "
                "friend_z_margin_above_enemy)"
            )
        configured_margin = float(self.cfg.enemy_height_control_margin)
        if configured_margin < 0.0:
            raise ValueError("enemy_height_control_margin cannot be negative")
        margin = min(
            configured_margin,
            0.25 * (hard_max - hard_min),
        )
        return hard_min, hard_max, hard_min + margin, hard_max - margin

    def _clip_enemy_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        """Apply the PSRO target's horizontal and vertical speed limits."""
        clipped = velocity.clone()
        xy_speed = torch.linalg.norm(clipped[..., :2], dim=-1, keepdim=True)
        clipped[..., :2] /= torch.clamp(
            xy_speed / float(self.cfg.enemy_v_max_xy), min=1.0
        )
        clipped[..., 2].clamp_(
            -float(self.cfg.enemy_v_max_z),
            float(self.cfg.enemy_v_max_z),
        )
        return clipped

    def _normalized_action_to_velocity(
        self, action: torch.Tensor
    ) -> torch.Tensor:
        velocity = action.clamp(-1.0, 1.0).clone()
        velocity[..., :2] *= float(self.cfg.enemy_v_max_xy)
        velocity[..., 2] *= float(self.cfg.enemy_v_max_z)
        return self._clip_enemy_velocity(velocity)

    def _velocity_to_normalized_action(
        self, velocity: torch.Tensor
    ) -> torch.Tensor:
        action = velocity.clone()
        action[..., :2] /= float(self.cfg.enemy_v_max_xy)
        action[..., 2] /= float(self.cfg.enemy_v_max_z)
        return action.clamp(-1.0, 1.0)


    def _pre_enemy_physics_step(self) -> None:
        """Choose one target velocity command at the 50 Hz action rate.

        APF policies emit physical m/s commands (``velocity``). Learned and
        externally trained policies emit actions in [-1, 1]
        (``normalized_velocity``); both paths use the same speed-limited
        controller command.
        """
        self._sync_friend_state_from_sim()
        if self._uses_baseline_apf_dynamics():
            return
        self._sync_enemy_state_from_sim()
        observations = self.get_evader_observations(sync_state=False)
        self._enemy_velocity_actions.zero_()
        self._enemy_velocity_command.zero_()
        for env_ids, policy in self._evader_policy_router.policy_groups():
            action = policy.act(
                {
                    "env_ids": env_ids,
                    "policy_observations": observations[env_ids],
                    "all_enemy_pos": self.enemy_pos,
                    "all_enemy_frozen": self.enemy_frozen,
                }
            )
            expected = (int(env_ids.numel()), self.E, 3)
            if tuple(action.command.shape) != expected:
                raise ValueError(
                    f"Evader {policy.strategy_id} returned shape "
                    f"{tuple(action.command.shape)}, expected {expected}"
                )
            if action.mode == "velocity":
                velocity = self._clip_enemy_velocity(action.command)
                normalized_action = self._velocity_to_normalized_action(
                    velocity
                )
            elif action.mode == "normalized_velocity":
                normalized_action = action.command.clamp(-1.0, 1.0)
                velocity = self._normalized_action_to_velocity(
                    normalized_action
                )
            else:
                raise ValueError(
                    f"Evader {policy.strategy_id} returned unknown mode "
                    f"{action.mode!r}"
                )
            self._enemy_velocity_actions[env_ids] = (
                normalized_action.detach()
            )
            self._enemy_velocity_command[env_ids] = (
                velocity.detach()
            )

        active = self._enemy_exists_mask & (~self.enemy_frozen)
        self._enemy_velocity_command.mul_(active.unsqueeze(-1))

    # ------------------------------------------------------------------
    # Physics-step integration and low-level controller
    # ------------------------------------------------------------------

    def _compute_enemy_velocity_step(
        self,
        en_pos: torch.Tensor,
        enemy_frozen: torch.Tensor,
        update_env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Provide target velocity to the base class's CCD physics loop."""
        if self._uses_baseline_apf_dynamics():
            return self._compute_apf_enemy_velocity_step(
                en_pos, enemy_frozen
            )
        return torch.where(
            enemy_frozen.unsqueeze(-1),
            torch.zeros_like(self.enemy_vel),
            self.enemy_vel,
        )

    def _advance_enemy_dynamics(
        self,
        en_pos0: torch.Tensor,
        enemy_vel_step: torch.Tensor,
        enemy_frozen: torch.Tensor,
        dt: float,
    ) -> None:
        """Advance targets through kinematics or the PhysX controller path."""
        if self._uses_baseline_apf_dynamics():
            SwarmInterceptionEnv._advance_enemy_dynamics(
                self, en_pos0, enemy_vel_step, enemy_frozen, dt
            )
            self._write_kinematic_enemy_state_to_sim()
            self._refresh_enemy_cache()
            return

        del en_pos0, enemy_vel_step
        self._freeze_newly_captured_enemies()
        active = self._enemy_exists_mask & (~enemy_frozen)
        hold_position = torch.where(
            self._enemy_exists_mask.unsqueeze(-1),
            self.enemy_capture_pos,
            self._enemy_p_desired,
        )
        self._enemy_p_desired.copy_(
            torch.where(
                active.unsqueeze(-1),
                self._enemy_p_desired,
                hold_position,
            )
        )
        self._enemy_v_desired.copy_(
            torch.where(
                active.unsqueeze(-1),
                self._enemy_v_desired,
                torch.zeros_like(self._enemy_v_desired),
            )
        )
        previous_velocity = self._enemy_v_desired.clone()
        velocity_command = self._enemy_velocity_command
        velocity_delta = velocity_command - previous_velocity
        delta_norm = torch.linalg.norm(
            velocity_delta, dim=-1, keepdim=True
        )
        max_delta = float(self.cfg.a_max) * dt
        velocity_delta /= torch.clamp(delta_norm / max_delta, min=1.0)
        next_velocity = self._clip_enemy_velocity(
            previous_velocity + velocity_delta
        )
        self._enemy_v_desired.copy_(
            next_velocity * active.unsqueeze(-1)
        )
        self._enemy_acceleration_desired.copy_(
            (self._enemy_v_desired - previous_velocity) / dt
        )
        self._enemy_p_desired.add_(
            0.5 * (previous_velocity + self._enemy_v_desired) * dt
        )

        xy_speed = torch.linalg.norm(
            self._enemy_v_desired[..., :2], dim=-1
        )
        target_heading = torch.atan2(
            self._enemy_v_desired[..., 1],
            self._enemy_v_desired[..., 0],
        )
        heading_error = self._wrap_pi(
            target_heading - self._enemy_yaw_desired
        )
        yaw_rate = (
            float(self.cfg.enemy_heading_tracking_gain) * heading_error
        ).clamp(
            -float(self.cfg.yaw_rate_max),
            float(self.cfg.yaw_rate_max),
        )
        self._enemy_yaw_rate_desired.copy_(
            torch.where(
                active & (xy_speed > 1e-3),
                yaw_rate,
                torch.zeros_like(yaw_rate),
            )
        )
        self._enemy_yaw_desired.copy_(
            torch.where(
                active,
                self._wrap_pi(
                    self._enemy_yaw_desired
                    + self._enemy_yaw_rate_desired * dt
                ),
                self._enemy_yaw_desired,
            )
        )
        if self._friendly_model == "axis":
            self.enemy_pos.copy_(self._enemy_p_desired)
            self.enemy_vel.copy_(self._enemy_v_desired)
            self._enemy_heading.copy_(self._enemy_yaw_desired)
            half_yaw = 0.5 * self._enemy_heading
            self._enemy_quat_w.zero_()
            self._enemy_quat_w[..., 0] = torch.cos(half_yaw)
            self._enemy_quat_w[..., 3] = torch.sin(half_yaw)
            self._enemy_ang_vel_w.zero_()
            self._enemy_ang_vel_w[..., 2] = self._enemy_yaw_rate_desired
            self._enemy_tracking_error.zero_()
            self._refresh_enemy_cache()
            return
        self._update_enemy_controller()

        delayed_thrust = self._enemy_thrust_buffer.popleft()
        delayed_torque = self._enemy_torque_buffer.popleft()
        self._enemy_thrust_buffer.append(
            self._enemy_thrust_desired.clone()
        )
        self._enemy_torque_buffer.append(
            self._enemy_torque_desired.clone()
        )
        self.enemy_rigid_objects.set_external_force_and_torque(
            delayed_thrust, delayed_torque
        )
        self._refresh_enemy_cache()

    def _write_kinematic_enemy_state_to_sim(self) -> None:
        """Mirror baseline APF state to the target spheres for rendering."""
        xy_speed = torch.linalg.norm(self.enemy_vel[..., :2], dim=-1)
        heading = torch.atan2(self.enemy_vel[..., 1], self.enemy_vel[..., 0])
        self._enemy_heading.copy_(
            torch.where(
                xy_speed > 1e-6,
                heading,
                self._enemy_heading,
            )
        )
        half_yaw = 0.5 * self._enemy_heading
        self._enemy_quat_w.zero_()
        self._enemy_quat_w[..., 0] = torch.cos(half_yaw)
        self._enemy_quat_w[..., 3] = torch.sin(half_yaw)
        self._enemy_ang_vel_w.zero_()

        if self._friendly_model == "axis":
            return
        state = self.enemy_rigid_objects.data.object_state_w.clone()
        state[..., :3] = self.enemy_pos
        state[..., 3:7] = self._enemy_quat_w
        state[..., 7:10] = self.enemy_vel
        state[..., 10:13] = 0.0
        self.enemy_rigid_objects.write_object_state_to_sim(state)
        zeros = torch.zeros_like(self.enemy_pos)
        self.enemy_rigid_objects.set_external_force_and_torque(zeros, zeros)

    # ------------------------------------------------------------------
    # Capture handling, low-level control and physics reset
    # ------------------------------------------------------------------

    def _freeze_newly_captured_enemies(self) -> None:
        newly_captured = (
            self._newly_frozen_enemy
            & self._enemy_exists_mask
            & (~self._enemy_dynamics_failure)
        )
        affected_env_ids = torch.nonzero(
            newly_captured.any(dim=1), as_tuple=False
        ).squeeze(-1)
        if affected_env_ids.numel() == 0:
            return

        mask = newly_captured[affected_env_ids]
        if self._friendly_model == "axis":
            state = torch.cat(
                (self.enemy_pos[affected_env_ids],
                 self._enemy_quat_w[affected_env_ids],
                 self.enemy_vel[affected_env_ids],
                 self._enemy_ang_vel_w[affected_env_ids]),
                dim=-1,
            )
        else:
            state = self.enemy_rigid_objects.data.object_state_w[
                affected_env_ids
            ].clone()
        state[..., :3] = torch.where(
            mask.unsqueeze(-1),
            self.enemy_capture_pos[affected_env_ids],
            state[..., :3],
        )
        state[..., 7:13] = torch.where(
            mask.unsqueeze(-1),
            torch.zeros_like(state[..., 7:13]),
            state[..., 7:13],
        )
        if self._friendly_model == "axis":
            self.enemy_pos[affected_env_ids] = state[..., :3]
            self.enemy_vel[affected_env_ids] = state[..., 7:10]
            self._enemy_ang_vel_w[affected_env_ids] = state[..., 10:13]
        else:
            self.enemy_rigid_objects.write_object_state_to_sim(
                state, env_ids=affected_env_ids
            )

        capture_position = self.enemy_capture_pos[affected_env_ids]
        for buffer in (
            self._enemy_p_desired,
            self._enemy_velocity_command,
            self._enemy_v_desired,
            self._enemy_acceleration_desired,
            self._enemy_thrust_desired,
            self._enemy_torque_desired,
        ):
            replacement = (
                capture_position
                if buffer is self._enemy_p_desired
                else torch.zeros_like(buffer[affected_env_ids])
            )
            buffer[affected_env_ids] = torch.where(
                mask.unsqueeze(-1),
                replacement,
                buffer[affected_env_ids],
            )
        self._enemy_yaw_rate_desired[affected_env_ids] = torch.where(
            mask,
            torch.zeros_like(
                self._enemy_yaw_rate_desired[affected_env_ids]
            ),
            self._enemy_yaw_rate_desired[affected_env_ids],
        )
        for delayed in self._enemy_thrust_buffer:
            delayed[affected_env_ids] = torch.where(
                mask.unsqueeze(-1),
                torch.zeros_like(delayed[affected_env_ids]),
                delayed[affected_env_ids],
            )
        for delayed in self._enemy_torque_buffer:
            delayed[affected_env_ids] = torch.where(
                mask.unsqueeze(-1),
                torch.zeros_like(delayed[affected_env_ids]),
                delayed[affected_env_ids],
            )

    def _update_enemy_controller(self) -> None:
        control_env_ids = torch.nonzero(
            self._enemy_control_counter
            % int(self.cfg.control_decimation)
            == 0,
            as_tuple=False,
        ).squeeze(-1)
        if control_env_ids.numel():
            root_state = self.enemy_rigid_objects.data.object_state_w[
                control_env_ids
            ]
            active = (
                self._enemy_exists_mask[control_env_ids]
                & (~self.enemy_frozen[control_env_ids])
            )
            hold_position = torch.where(
                self._enemy_exists_mask[control_env_ids].unsqueeze(-1),
                self.enemy_capture_pos[control_env_ids],
                self._enemy_p_desired[control_env_ids],
            )
            p_desired = torch.where(
                active.unsqueeze(-1),
                self._enemy_p_desired[control_env_ids],
                hold_position,
            )
            v_desired = torch.where(
                active.unsqueeze(-1),
                self._enemy_v_desired[control_env_ids],
                torch.zeros_like(self._enemy_v_desired[control_env_ids]),
            )
            a_desired = torch.where(
                active.unsqueeze(-1),
                self._enemy_acceleration_desired[control_env_ids],
                torch.zeros_like(
                    self._enemy_acceleration_desired[control_env_ids]
                ),
            )
            state_desired = torch.cat(
                (
                    p_desired,
                    v_desired,
                    a_desired,
                    torch.zeros_like(a_desired),
                    self._enemy_yaw_desired[
                        control_env_ids
                    ].unsqueeze(-1),
                    torch.where(
                        active,
                        self._enemy_yaw_rate_desired[control_env_ids],
                        torch.zeros_like(
                            self._enemy_yaw_rate_desired[control_env_ids]
                        ),
                    ).unsqueeze(-1),
                ),
                dim=-1,
            )
            count = int(control_env_ids.numel())
            root_flat = root_state.transpose(0, 1).reshape(-1, 13)
            desired_flat = state_desired.transpose(0, 1).reshape(-1, 14)
            _, thrust, _, _, torque = self.evader_controller.get_control(
                root_flat,
                desired_flat,
                self._target_ctrl_ids(control_env_ids),
            )
            thrust_vector = torch.cat(
                (
                    torch.zeros(
                        thrust.shape[0],
                        2,
                        device=self.device,
                        dtype=thrust.dtype,
                    ),
                    thrust.unsqueeze(-1),
                ),
                dim=-1,
            )
            self._enemy_thrust_desired[control_env_ids] = (
                thrust_vector.reshape(self.E, count, 3).transpose(0, 1)
            )
            self._enemy_torque_desired[control_env_ids] = (
                torque.reshape(self.E, count, 3).transpose(0, 1)
            )
            self._enemy_tracking_error[control_env_ids] = (
                p_desired - root_state[..., :3]
            )
            self._enemy_control_counter[control_env_ids] = 0
        self._enemy_control_counter.add_(1)

    def _reset_enemy_dynamics(self, env_ids: torch.Tensor) -> None:
        env_ids = torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        )
        to_goal_xy = (
            self._goal_e[env_ids, None, :2]
            - self.enemy_pos[env_ids, :, :2]
        )
        heading = torch.atan2(to_goal_xy[..., 1], to_goal_xy[..., 0])
        exists = self._enemy_exists_mask[env_ids]

        positions = self.enemy_pos[env_ids].clone()
        _, _, control_min, control_max = self._enemy_height_limits()
        origin_z = self.terrain.env_origins[env_ids, None, 2]
        positions[..., 2].clamp_(
            min=origin_z + control_min,
            max=origin_z + control_max,
        )
        inactive_position = self.terrain.env_origins[env_ids, None, :].expand(
            -1, self.E, -1
        ).clone()
        inactive_position[..., 2] -= 10.0
        inactive_position[..., 0] += torch.arange(
            self.E, device=self.device, dtype=positions.dtype
        ).unsqueeze(0)
        positions = torch.where(
            exists.unsqueeze(-1), positions, inactive_position
        )
        initial_velocity = torch.zeros_like(positions)
        if hasattr(self, "_evader_policy_router") and (
            str(self.cfg.enemy_policy_mode).lower() == "apf"
        ):
            # The original kinematic APF task starts every target at its APF
            # velocity. Preserve that initial observation/distribution while
            # keeping all subsequent motion on the PhysX Controller path.
            apf_velocity = self._compute_apf_enemy_velocity_step(
                self.enemy_pos, self.enemy_frozen
            )[env_ids]
            initial_velocity = (
                apf_velocity
                if self._uses_baseline_apf_dynamics()
                else self._clip_enemy_velocity(apf_velocity)
            )
            initial_velocity.mul_(exists.unsqueeze(-1))

        half_yaw = 0.5 * heading
        quaternion = torch.zeros(
            env_ids.numel(),
            self.E,
            4,
            device=self.device,
            dtype=positions.dtype,
        )
        quaternion[..., 0] = torch.cos(half_yaw)
        quaternion[..., 3] = torch.sin(half_yaw)
        state = torch.zeros(
            env_ids.numel(),
            self.E,
            13,
            device=self.device,
            dtype=positions.dtype,
        )
        state[..., :3] = positions
        state[..., 3:7] = quaternion
        state[..., 7:10] = initial_velocity
        if self._friendly_model == "drone":
            self.enemy_rigid_objects.write_object_state_to_sim(
                state, env_ids=env_ids
            )

        self.enemy_pos[env_ids] = positions
        self.enemy_vel[env_ids] = initial_velocity
        self._enemy_quat_w[env_ids] = quaternion
        self._enemy_ang_vel_w[env_ids] = 0.0
        self._enemy_heading[env_ids] = heading
        self._enemy_p_desired[env_ids] = positions
        self._enemy_velocity_command[env_ids] = initial_velocity
        self._enemy_v_desired[env_ids] = initial_velocity
        self._enemy_acceleration_desired[env_ids] = 0.0
        self._enemy_yaw_desired[env_ids] = heading
        self._enemy_yaw_rate_desired[env_ids] = 0.0
        self._enemy_thrust_desired[env_ids] = 0.0
        self._enemy_torque_desired[env_ids] = 0.0
        self._enemy_tracking_error[env_ids] = 0.0
        self._enemy_control_counter[env_ids] = 0
        if self.evader_controller is not None:
            self.evader_controller.reset(self._target_ctrl_ids(env_ids))
        for value in self._enemy_thrust_buffer:
            value[env_ids] = 0.0
        for value in self._enemy_torque_buffer:
            value[env_ids] = 0.0
        zeros = torch.zeros(
            env_ids.numel(),
            self.E,
            3,
            device=self.device,
            dtype=positions.dtype,
        )
        if self._friendly_model == "drone":
            self.enemy_rigid_objects.set_external_force_and_torque(
                zeros, zeros, env_ids=env_ids
            )
        self._refresh_enemy_cache()

    # ------------------------------------------------------------------
    # Evader observation used by the separate PPO learner
    # ------------------------------------------------------------------

    def get_evader_observation_dim(self) -> int:
        """Return the observation width used to construct the evader actor."""
        k_pursuers = min(self.M, int(self.cfg.enemy_obs_k_pursuers))
        k_teammates = min(max(self.E - 1, 0), int(self.cfg.enemy_obs_k_teammates))
        return 6 + 7 * k_pursuers + 7 * k_teammates

    @torch.no_grad()
    def get_evader_observations(
        self, *, sync_state: bool = True
    ) -> torch.Tensor:
        """Build decentralized target observations with shape ``[N, E, D]``."""
        if sync_state:
            self._sync_friend_state_from_sim()
            self._sync_enemy_state_from_sim()
        N, E, M = self.num_envs, self.E, self.M
        dtype, device = self.enemy_pos.dtype, self.device
        if E == 0:
            return torch.zeros(
                N, 0, self.get_evader_observation_dim(), device=device, dtype=dtype
            )

        goal_rel = self._goal_e[:, None, :] - self.enemy_pos
        heading = self._enemy_heading
        own = torch.cat([goal_rel, self.enemy_vel], dim=-1)

        k_pursuers = min(M, int(self.cfg.enemy_obs_k_pursuers))
        pursuer_features = torch.zeros(
            N, E, k_pursuers, 7, device=device, dtype=dtype
        )
        if M > 0 and k_pursuers > 0:
            rel_p = self.fr_pos.unsqueeze(1) - self.enemy_pos.unsqueeze(2)
            rel_p_vel = self.fr_vel_w.unsqueeze(1) - self.enemy_vel.unsqueeze(2)
            distance = torch.linalg.norm(rel_p, dim=-1)
            bearing = torch.atan2(rel_p[..., 1], rel_p[..., 0])
            bearing_error = torch.abs(
                self._wrap_pi(bearing - heading.unsqueeze(-1))
            )
            half_fov = 0.5 * math.radians(float(self.cfg.enemy_sensor_fov_deg))
            valid = (
                self.friend_enabled.unsqueeze(1)
                & (~self.friend_frozen).unsqueeze(1)
                & (distance <= float(self.cfg.enemy_sensor_range))
                & (bearing_error <= half_fov + 1e-6)
            )
            indices = distance.masked_fill(~valid, 1e6).argsort(dim=-1)[
                ..., :k_pursuers
            ]
            gather3 = indices.unsqueeze(-1).expand(-1, -1, -1, 3)
            selected_valid = torch.gather(valid, 2, indices).unsqueeze(-1)
            pursuer_features = torch.cat(
                [
                    torch.gather(rel_p, 2, gather3) * selected_valid,
                    torch.gather(rel_p_vel, 2, gather3) * selected_valid,
                    selected_valid.to(dtype),
                ],
                dim=-1,
            )

        k_teammates = min(max(E - 1, 0), int(self.cfg.enemy_obs_k_teammates))
        teammate_features = torch.zeros(
            N, E, k_teammates, 7, device=device, dtype=dtype
        )
        if E > 1 and k_teammates > 0:
            rel_t = (
                self.enemy_pos.unsqueeze(1)
                - self.enemy_pos.unsqueeze(2)
            )
            rel_t_vel = (
                self.enemy_vel.unsqueeze(1)
                - self.enemy_vel.unsqueeze(2)
            )
            distance = torch.linalg.norm(rel_t, dim=-1)
            eye = torch.eye(E, device=device, dtype=torch.bool).unsqueeze(0)
            valid = (
                (~eye)
                & self._enemy_exists_mask.unsqueeze(1)
                & (~self.enemy_frozen).unsqueeze(1)
            )
            indices = distance.masked_fill(~valid, 1e6).argsort(dim=-1)[
                ..., :k_teammates
            ]
            gather3 = indices.unsqueeze(-1).expand(-1, -1, -1, 3)
            selected_valid = torch.gather(valid, 2, indices).unsqueeze(-1)
            teammate_features = torch.cat(
                [
                    torch.gather(rel_t, 2, gather3) * selected_valid,
                    torch.gather(rel_t_vel, 2, gather3) * selected_valid,
                    selected_valid.to(dtype),
                ],
                dim=-1,
            )

        observations = torch.cat(
            [
                own,
                pursuer_features.reshape(N, E, -1),
                teammate_features.reshape(N, E, -1),
            ],
            dim=-1,
        )
        active = (
            self._enemy_exists_mask & (~self.enemy_frozen)
        ).unsqueeze(-1).to(dtype)
        return observations * active

    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Isaac Lab callback for pursuer observations.

        Evader PPO observations are intentionally read through
        :meth:`get_evader_observations`.
        """
        self._sync_enemy_state_from_sim()
        return super()._get_observations()

    # ------------------------------------------------------------------
    # Pursuer behavior after an overshoot
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _compute_pursuer_overshoot_mask(self) -> torch.Tensor:
        """Match the base reward's axis-projection overshoot condition."""
        friend_active = self.friend_enabled & (~self.friend_frozen)
        enemy_active = self._enemy_exists_mask & (~self.enemy_frozen)
        has_both = friend_active.any(dim=1) & enemy_active.any(dim=1)

        axis_xy = self._axis_hat[..., :2]
        axis_xy = axis_xy / torch.linalg.norm(
            axis_xy, dim=-1, keepdim=True
        ).clamp_min(1e-6)
        axis = torch.cat(
            [axis_xy, torch.zeros_like(self._axis_hat[..., 2:3])], dim=-1
        )
        friend_projection = (
            (self.fr_pos - self._goal_e.unsqueeze(1)) * axis.unsqueeze(1)
        ).sum(dim=-1)
        enemy_projection = (
            (self.enemy_pos - self._goal_e.unsqueeze(1)) * axis.unsqueeze(1)
        ).sum(dim=-1)
        friend_min = friend_projection.masked_fill(
            ~friend_active, float("inf")
        ).amin(dim=1, keepdim=True)
        leaked_enemy = enemy_active & (
            enemy_projection
            < friend_min - float(getattr(self.cfg, "leak_margin", 1.0))
        )
        return has_both & leaked_enemy.any(dim=1)

    @torch.no_grad()
    def _latch_pursuer_hover_after_overshoot(self) -> None:
        if not bool(self.cfg.pursuer_hover_after_overshoot):
            return
        newly_overshot = (
            self._compute_pursuer_overshoot_mask()
            & (~self._pursuer_overshoot_hover)
        )
        if not newly_overshot.any():
            return
        self._pursuer_overshoot_hover |= newly_overshot
        self._pursuer_hover_position[newly_overshot] = self.fr_pos[
            newly_overshot
        ]
        self._pursuer_hover_yaw[newly_overshot] = self.yaw[
            newly_overshot
        ].unsqueeze(-1)
        self._apply_pursuer_hover_state()

    @torch.no_grad()
    def _compute_pursuer_abnormal_height_mask(self) -> torch.Tensor:
        """Return active pursuers outside the normal, non-reset altitude band."""
        friend_active = self.friend_enabled & (~self.friend_frozen)
        origin_z = self.terrain.env_origins[:, 2].unsqueeze(1)
        friend_height = self.fr_pos[..., 2] - origin_z
        enemy_height = self.enemy_pos[..., 2] - origin_z
        enemy_active = self._enemy_exists_mask & (~self.enemy_frozen)
        enemy_height_max = enemy_height.masked_fill(
            ~enemy_active, float("-inf")
        ).amax(dim=1)
        configured_upper = torch.full_like(
            enemy_height_max, float(self.cfg.friend_cyl_z_band_high)
        )
        dynamic_upper = enemy_height_max + float(
            getattr(self.cfg, "friend_z_margin_above_enemy", 0.1)
        )
        upper = torch.maximum(configured_upper, dynamic_upper).unsqueeze(1)
        lower = float(self.cfg.friend_cyl_z_band_low)
        finite = torch.isfinite(friend_height)
        return (
            friend_active
            & finite
            & ((friend_height < lower) | (friend_height > upper))
        )

    @torch.no_grad()
    def _latch_pursuer_hover_on_abnormal_height(self) -> None:
        if not bool(self.cfg.pursuer_hover_on_abnormal_height):
            return
        newly_abnormal = (
            self._compute_pursuer_abnormal_height_mask()
            & (~self._pursuer_height_hover)
        )
        if not newly_abnormal.any():
            return
        self._pursuer_height_hover |= newly_abnormal
        self._pursuer_hover_position[newly_abnormal] = self.fr_pos[
            newly_abnormal
        ]
        self._pursuer_hover_yaw[newly_abnormal] = self.yaw[
            newly_abnormal
        ].unsqueeze(-1)

    @torch.no_grad()
    def _apply_pursuer_hover_state(self) -> None:
        hover = (
            self._pursuer_overshoot_hover.unsqueeze(1)
            | self._pursuer_height_hover
        )
        if not hover.any():
            return
        for index, agent in enumerate(self.possible_agents):
            mask = hover[:, index] & self.friend_enabled[:, index] & (
                ~self.friend_frozen[:, index]
            )
            if not mask.any():
                continue
            self.p_desired[agent][mask] = self._pursuer_hover_position[
                mask, index
            ]
            self.v_desired[agent][mask] = 0.0
            self.a_desired[agent][mask] = 0.0
            self.j_desired[agent][mask] = 0.0
            self.prev_a_desired[agent][mask] = 0.0
            self.a_desired_smoothed[agent][mask] = 0.0
            self.yaw_desired[agent][mask] = self._pursuer_hover_yaw[
                mask, index
            ]
            self.yaw_dot_desired[agent][mask] = 0.0
            self._current_actions[mask, index] = 0.0

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        """Isaac action callback for pursuers and per-pursuer hover safety.

        ``super()._pre_physics_step`` handles pursuer commands and then calls
        ``_pre_enemy_physics_step`` to select the evader command for this same
        action step.
        """
        self._sync_friend_state_from_sim()
        self._sync_enemy_state_from_sim()
        self._latch_pursuer_hover_on_abnormal_height()
        hover = (
            self._pursuer_overshoot_hover.unsqueeze(1)
            | self._pursuer_height_hover
        )
        if hover.any():
            actions = {
                agent: torch.where(
                    hover[:, index].unsqueeze(-1),
                    torch.zeros_like(actions[agent]),
                    actions[agent],
                )
                for index, agent in enumerate(self.possible_agents)
            }
        super()._pre_physics_step(actions)
        self._apply_pursuer_hover_state()

    def get_pursuer_overshoot_hover_mask(self) -> torch.Tensor:
        """Return environments whose pursuers no longer consume policy actions."""
        return self._pursuer_overshoot_hover.clone()

    # ------------------------------------------------------------------
    # Rewards: all evader terms are calculated once in this callback
    # ------------------------------------------------------------------

    def _effective_enemy_goal_radius(self) -> float:
        radius = float(self.cfg.enemy_goal_radius)
        if bool(self.cfg.enemy_goal_include_target_radius):
            radius += float(self.cfg.hit_radius)
        return radius

    def _compute_evader_goal_reached_step(
        self, active: torch.Tensor
    ) -> torch.Tensor:
        """Detect XY goal contact continuously over the latest env step."""
        start = self._evader_prev_position[..., :2]
        end = self.enemy_pos[..., :2]
        segment = end - start
        to_goal = self._goal_e[:, None, :2] - start
        segment_sq = segment.square().sum(dim=-1).clamp_min(1e-12)
        fraction = (
            (to_goal * segment).sum(dim=-1) / segment_sq
        ).clamp(0.0, 1.0)
        nearest = start + fraction.unsqueeze(-1) * segment
        distance_sq = (
            nearest - self._goal_e[:, None, :2]
        ).square().sum(dim=-1)
        return active & (
            distance_sq <= self._effective_enemy_goal_radius() ** 2
        )

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        """Compute evader reward once, then return the base pursuer rewards."""
        self._sync_friend_state_from_sim()
        self._sync_enemy_state_from_sim()
        dtype = self.enemy_pos.dtype
        exists = self._enemy_exists_mask
        active = exists & (~self.enemy_frozen)
        # DirectMARLEnv calls _get_dones before _get_rewards. The former owns
        # the current-step breach detection so rewards, outcomes and resets all
        # consume the exact same mask.
        zeros = torch.zeros_like(self._evader_rewards)
        distance_sq = (
            self.enemy_pos[..., :2] - self._goal_e[:, None, :2]
        ).square().sum(dim=-1)
        base_goal_any = (
            active
            & (distance_sq < float(self.cfg.enemy_goal_radius) ** 2)
        ).any(dim=1)
        enemy_goal_mask = self._evader_goal_reached_step
        goal_distance = torch.linalg.norm(
            self.enemy_pos[..., :2] - self._goal_e[:, None, :2], dim=-1
        )
        progress = torch.where(
            active,
            self._evader_prev_goal_distance - goal_distance,
            torch.zeros_like(goal_distance),
        )
        components = {
            "progress": float(self.cfg.evader_progress_reward_weight) * progress,
            "breach": (
                team_breach_reward(
                    enemy_goal_mask,
                    exists,
                    float(self.cfg.evader_breach_reward_weight),
                ).to(device=self.device, dtype=dtype)
            ),
            "capture_penalty": (
                -float(self.cfg.evader_capture_penalty_weight)
                * self._newly_frozen_enemy.to(dtype)
            ),
            "survival": (
                float(self.cfg.evader_survival_reward_weight) * active.to(dtype)
            ),
            "action_smoothness_penalty": zeros.clone(),
            "separation_penalty": zeros.clone(),
            "height_boundary_penalty": zeros.clone(),
            "horizontal_boundary_penalty": zeros.clone(),
        }

        if self.cfg.evader_turn_smoothness_weight != 0.0:
            delta = (
                self._enemy_velocity_actions
                - self._last_enemy_velocity_actions
            ).square().mean(dim=-1)
            components["action_smoothness_penalty"] = (
                -float(self.cfg.evader_turn_smoothness_weight)
                * delta
                * active
            )

        if self.E > 1 and self.cfg.evader_separation_penalty_weight != 0.0:
            pair_distance = torch.linalg.norm(
                self.enemy_pos.unsqueeze(2) - self.enemy_pos.unsqueeze(1), dim=-1
            )
            eye = torch.eye(self.E, device=self.device, dtype=torch.bool).unsqueeze(0)
            valid_pair = (
                # 行 i 是仍可行动的受罚目标，列 j 包含已捕获的静止障碍物。
                (~eye) & exists.unsqueeze(1) & active.unsqueeze(2)
            )
            violation = (
                (float(self.cfg.evader_min_separation) - pair_distance).clamp_min(0.0)
                * valid_pair
            ).sum(dim=-1)
            components["separation_penalty"] = (
                -float(self.cfg.evader_separation_penalty_weight) * violation
            )

        # -------------------- 高度 / 水平边界二次惩罚（不修改动作或位置） --------------------
        height_weight = float(self.cfg.evader_height_boundary_penalty_weight)
        horizontal_weight = float(self.cfg.evader_horizontal_boundary_penalty_weight)
        height_margin = float(self.cfg.evader_height_boundary_margin)
        horizontal_margin = float(self.cfg.evader_horizontal_boundary_margin)
        for name, weight, margin in (
            ("height", height_weight, height_margin),
            ("horizontal", horizontal_weight, horizontal_margin),
        ):
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"evader_{name}_boundary_penalty_weight must be finite and nonnegative")
            if weight > 0.0 and (not math.isfinite(margin) or margin <= 0.0):
                raise ValueError(f"evader_{name}_boundary_margin must be finite and positive")
        if height_weight > 0.0 or horizontal_weight > 0.0:
            hard_min, hard_max, _, _ = self._enemy_height_limits()
            height = self.enemy_pos[..., 2] - self.terrain.env_origins[:, None, 2]
            local_xy = self.enemy_pos[..., :2] - self.terrain.env_origins[:, None, :2]
            finite_position = torch.isfinite(height) & torch.isfinite(local_xy).all(dim=-1)
            # 与主环境水平工作区一致；不是目标保护区半径。
            boundary_radius = float(self.cfg.enemy_cluster_ring_radius) + 3.0
            if not math.isfinite(boundary_radius) or boundary_radius <= 0.0:
                raise ValueError("Horizontal workspace radius must be finite and positive")
            # dones 先执行：本步刚因越界冻结的目标仍应收到这一步边界惩罚。
            receiver = exists & (
                (~self.enemy_frozen)
                | (self._newly_frozen_enemy & self._enemy_dynamics_failure)
            ) & finite_position
            safe_height = torch.where(finite_position, height, torch.full_like(height, (hard_min + hard_max) / 2))
            safe_xy = torch.where(finite_position.unsqueeze(-1), local_xy, torch.zeros_like(local_xy))
            radial_distance = torch.linalg.norm(safe_xy, dim=-1)
            if height_weight > 0.0:
                lower_violation = ((hard_min + height_margin - safe_height) / height_margin).clamp_min(0.0)
                upper_violation = ((safe_height - hard_max + height_margin) / height_margin).clamp_min(0.0)
                components["height_boundary_penalty"] = torch.where(
                    receiver,
                    -height_weight * float(self.step_dt) * (lower_violation.square() + upper_violation.square()),
                    zeros,
                )
            if horizontal_weight > 0.0:
                horizontal_violation = ((radial_distance - boundary_radius + horizontal_margin) / horizontal_margin).clamp_min(0.0)
                components["horizontal_boundary_penalty"] = torch.where(
                    receiver,
                    -horizontal_weight * float(self.step_dt) * horizontal_violation.square(),
                    zeros,
                )

        exists_float = exists.to(dtype)
        components = {
            name: value * exists_float for name, value in components.items()
        }
        rewards = torch.stack(tuple(components.values()), dim=0).sum(dim=0)
        components["total"] = rewards
        for name in self.EVADER_REWARD_COMPONENT_NAMES:
            self._evader_reward_components[name].copy_(
                components[name].detach()
            )

        self._evader_prev_goal_distance = torch.where(
            active, goal_distance, self._evader_prev_goal_distance
        )
        self._last_enemy_velocity_actions.copy_(
            self._enemy_velocity_actions.detach()
        )
        self._evader_prev_position.copy_(self.enemy_pos.detach())
        self._evader_rewards.copy_(rewards)
        pursuer_rewards = super()._get_rewards()
        additional_goal_reward = (
            self._evader_goal_reached_step.any(dim=1) & (~base_goal_any)
        )
        if additional_goal_reward.any():
            friend_active = (~self.friend_frozen).to(self.fr_pos.dtype)
            extra_penalty = (
                -float(self.cfg.enemy_reach_goal_penalty_weight)
                * additional_goal_reward.to(self.fr_pos.dtype).unsqueeze(1)
                * friend_active
            )
            for index, agent in enumerate(self.possible_agents):
                pursuer_rewards[agent] += extra_penalty[:, index]
            if "enemy_reach_goal" in self.episode_sums:
                self.episode_sums["enemy_reach_goal"] += extra_penalty
        self._latch_pursuer_hover_after_overshoot()
        return pursuer_rewards

    def get_evader_rewards(self) -> torch.Tensor:
        """Return the evader reward cached by the latest environment step."""
        return self._evader_rewards

    def get_evader_reward_components(self) -> dict[str, torch.Tensor]:
        """Return weighted reward terms cached by the latest step."""
        return {
            name: value.clone()
            for name, value in self._evader_reward_components.items()
        }

    def get_evader_active_mask(self) -> torch.Tensor:
        """Return targets that participate in the evader PPO loss."""
        return self._enemy_exists_mask & (~self.enemy_frozen)

    # ------------------------------------------------------------------
    # Diagnostics, termination, payoff and reset
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_evader_dynamics_metrics(self) -> dict[str, torch.Tensor]:
        self._sync_enemy_state_from_sim()
        active = self._enemy_exists_mask & (~self.enemy_frozen)
        weight = active.to(self.enemy_pos.dtype)
        denominator = weight.sum().clamp_min(1.0)

        def masked_mean(value: torch.Tensor) -> torch.Tensor:
            return (value * weight).sum() / denominator

        local_height = (
            self.enemy_pos[..., 2]
            - self.terrain.env_origins[:, None, 2]
        )
        speed = torch.linalg.norm(self.enemy_vel, dim=-1)
        tilt = self._tilt_deg_between_body_z_and_world_z(
            self._enemy_quat_w
        )
        tracking_error = torch.linalg.norm(
            self._enemy_tracking_error, dim=-1
        )
        return {
            "command_vx": masked_mean(self._enemy_velocity_actions[..., 0]),
            "command_vy": masked_mean(self._enemy_velocity_actions[..., 1]),
            "command_vz": masked_mean(self._enemy_velocity_actions[..., 2]),
            "speed": masked_mean(speed),
            "height": masked_mean(local_height),
            "tilt_deg": masked_mean(tilt),
            "tracking_error": masked_mean(tracking_error),
        }

    def _friend_too_close_mask(self) -> torch.Tensor:
        if self.M <= 1:
            return torch.zeros(
                self.num_envs, device=self.device, dtype=torch.bool
            )
        pair_distance = torch.linalg.norm(
            self.fr_pos.unsqueeze(2) - self.fr_pos.unsqueeze(1), dim=-1
        )
        eye = torch.eye(self.M, device=self.device, dtype=torch.bool).unsqueeze(0)
        valid_pair = (
            self.friend_enabled.unsqueeze(2)
            & self.friend_enabled.unsqueeze(1)
            & (~eye)
        )
        nearest = pair_distance.masked_fill(~valid_pair, float("inf")).amin(
            dim=(1, 2)
        )
        return nearest < float(self.cfg.friend_collision_reset_threshold)

    def _enemy_too_close_mask(self, active: torch.Tensor) -> torch.Tensor:
        return active_evaders_too_close(
            self.enemy_pos,
            active,
            float(self.cfg.enemy_collision_reset_threshold),
            exists=self._enemy_exists_mask,
        )

    def _get_dones(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Apply role-specific training terminations and cache the outcome."""
        self._sync_enemy_state_from_sim()
        role = str(self.cfg.psro_training_role).lower()
        active_before_failure = self._enemy_exists_mask & (~self.enemy_frozen)
        goal_distance_sq = (
            self.enemy_pos[..., :2] - self._goal_e[:, None, :2]
        ).square().sum(dim=-1)
        goal_reached_step = self._compute_evader_goal_reached_step(
            active_before_failure
        ) | (
            active_before_failure
            & (goal_distance_sq <= self._effective_enemy_goal_radius() ** 2)
        )
        self._evader_goal_reached_step.copy_(goal_reached_step)
        enemy_too_close = self._enemy_too_close_mask(active_before_failure)
        local_height = (
            self.enemy_pos[..., 2]
            - self.terrain.env_origins[:, None, 2]
        )
        finite = (
            torch.isfinite(self.enemy_pos).all(dim=-1)
            & torch.isfinite(self.enemy_vel).all(dim=-1)
            & torch.isfinite(self._enemy_quat_w).all(dim=-1)
            & torch.isfinite(self._enemy_ang_vel_w).all(dim=-1)
        )
        tilt = self._tilt_deg_between_body_z_and_world_z(
            self._enemy_quat_w
        )
        hard_min, hard_max, _, _ = self._enemy_height_limits()
        nonfinite_failure = active_before_failure & (~finite)
        recoverable_failure = active_before_failure & finite & (
            (local_height < hard_min)
            | (local_height > hard_max)
            | (tilt > float(self.cfg.enemy_max_tilt_deg))
        )
        # While learning the pursuer, an opponent's recoverable controller
        # excursion must not end the learner's episode. Non-finite simulator
        # state remains fatal in every mode.
        if role == "pursuer":
            dynamics_failure = nonfinite_failure
            self._enemy_recoverable_failure_ignored |= recoverable_failure
        else:
            dynamics_failure = nonfinite_failure | recoverable_failure
        if dynamics_failure.any():
            safe_position = torch.where(
                torch.isfinite(self.enemy_pos),
                self.enemy_pos,
                self._enemy_p_desired,
            )
            self.enemy_capture_pos.copy_(
                torch.where(
                    dynamics_failure.unsqueeze(-1),
                    safe_position,
                    self.enemy_capture_pos,
                )
            )
            self._enemy_dynamics_failure |= dynamics_failure
            self._newly_frozen_enemy |= dynamics_failure
            self.enemy_frozen |= dynamics_failure

        dones, truncs = super()._get_dones()
        base_done = next(iter(dones.values())).clone()
        timeout = next(iter(truncs.values()))
        termination_masks = getattr(self, "_last_termination_masks", {})
        goal_any = self._evader_goal_reached_step.any(dim=1)
        # A completed breach wins over a simultaneous target-target contact.
        enemy_too_close_terminal = enemy_too_close & (~goal_any)
        success_all = (
            (~self._enemy_exists_mask) | self.enemy_frozen
        ).all(dim=1)

        if role == "evader":
            # Pursuer attitude, collision and workspace failures do not end an
            # evader-learning episode. The pursuer safety layer can hover an
            # affected vehicle while the target continues its task.
            numerical_failure = termination_masks.get(
                "nan_or_inf", torch.zeros_like(base_done)
            )
            role_done = (
                numerical_failure
                | goal_any
                | enemy_too_close_terminal
                | success_all
            )
            dones = {agent: role_done for agent in self.possible_agents}

            filtered_masks = {
                name: torch.zeros_like(role_done)
                for name in (*termination_masks, "enemy_too_close")
            }
            remaining = role_done.clone()
            filtered_masks["nan_or_inf"] = remaining & numerical_failure
            remaining &= ~filtered_masks["nan_or_inf"]
            filtered_masks["enemy_goal"] = remaining & goal_any
            remaining &= ~filtered_masks["enemy_goal"]
            filtered_masks["enemy_too_close"] = (
                remaining & enemy_too_close_terminal
            )
            remaining &= ~filtered_masks["enemy_too_close"]
            filtered_masks["success_all_enemies"] = remaining & success_all
            remaining &= ~filtered_masks["success_all_enemies"]
            filtered_masks["other"] = remaining
            filtered_masks["timeout"] = (~role_done) & timeout
            termination_masks = filtered_masks
            self._last_termination_masks = {
                name: mask.detach().clone()
                for name, mask in termination_masks.items()
            }

            if not hasattr(self, "extras") or self.extras is None:
                self.extras = {}
            self.extras["termination"] = {
                "done_total": int((role_done | timeout).sum().item()),
                **{
                    name: int(mask.sum().item())
                    for name, mask in termination_masks.items()
                },
            }

        elif enemy_too_close_terminal.any():
            previous_done = next(iter(dones.values()))
            additional_enemy_close = enemy_too_close_terminal & (~previous_done)
            dones = {
                agent: value | enemy_too_close_terminal
                for agent, value in dones.items()
            }
            termination_masks["enemy_too_close"] = additional_enemy_close
            if "timeout" in termination_masks:
                termination_masks["timeout"] &= ~additional_enemy_close

        base_ended = next(iter(dones.values())) | timeout
        additional_goal = goal_any & (~base_ended)
        if goal_any.any():
            dones = {
                agent: value | goal_any for agent, value in dones.items()
            }
        if additional_goal.any() and "enemy_goal" in termination_masks:
            termination_masks["enemy_goal"] |= additional_goal
        done = next(iter(dones.values()))
        ended = done | timeout
        active = self._enemy_exists_mask & (~self.enemy_frozen)
        dynamics_failure_count = (
            self._enemy_dynamics_failure & self._enemy_exists_mask
        ).sum(dim=1)
        captured_count = (
            self.enemy_frozen
            & self._enemy_exists_mask
            & (~self._enemy_dynamics_failure)
        ).sum(dim=1)
        breached_count = self._evader_goal_reached_step.sum(dim=1)
        target_count = self._enemy_exists_mask.sum(dim=1).clamp_min(1)
        capture_fraction = captured_count.to(
            self.fr_pos.dtype
        ) / target_count.to(self.fr_pos.dtype)
        payoff = torch.where(
            breached_count > 0,
            torch.full_like(capture_fraction, -1.0),
            capture_fraction,
        )
        outcome = {
            "ended_mask": ended.detach().clone(),
            "captured_count": captured_count.detach().clone(),
            "dynamics_failure_count": dynamics_failure_count.detach().clone(),
            "ignored_enemy_recoverable_failure_count": (
                self._enemy_recoverable_failure_ignored
                & self._enemy_exists_mask
            ).sum(dim=1).detach().clone(),
            "breached_count": breached_count.detach().clone(),
            "target_count": target_count.detach().clone(),
            "payoff": payoff.detach().clone(),
            "pursuer_overshoot_hover": (
                self._pursuer_overshoot_hover.detach().clone()
            ),
            "pursuer_height_hover": (
                self._pursuer_height_hover.detach().clone()
            ),
            "success": (
                ((~self._enemy_exists_mask) | self.enemy_frozen).all(dim=1)
            ).detach().clone(),
            "timeout": timeout.detach().clone(),
            "collision": (
                (self._episode_collision_steps > 0)
                | self._friend_too_close_mask()
                | enemy_too_close_terminal
            ).detach().clone(),
            "episode_time": (
                self.episode_length_buf.to(self.fr_pos.dtype) * float(self.step_dt)
            ).detach().clone(),
            "friend_min_height": (
                self.fr_pos[..., 2]
                - self.terrain.env_origins[:, None, 2]
            ).amin(dim=1).detach().clone(),
            "friend_max_height": (
                self.fr_pos[..., 2]
                - self.terrain.env_origins[:, None, 2]
            ).amax(dim=1).detach().clone(),
        }
        for name, mask in termination_masks.items():
            outcome[f"termination_{name}"] = mask
        self._psro_last_outcomes = outcome
        if not hasattr(self, "extras") or self.extras is None:
            self.extras = {}
        self.extras["psro_episode"] = outcome
        return dones, truncs

    def get_psro_last_outcomes(self) -> dict[str, torch.Tensor]:
        """Return the outcome cached by the latest ``_get_dones`` callback."""
        return self._psro_last_outcomes

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = torch.arange(
                self.num_envs, device=self.device, dtype=torch.long
            )
        else:
            env_ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            )
        super()._reset_idx(env_ids)

        if hasattr(self, "_pursuer_overshoot_hover"):
            self._pursuer_overshoot_hover[env_ids] = False
            self._pursuer_height_hover[env_ids] = False
            self._pursuer_hover_position[env_ids] = 0.0
            self._pursuer_hover_yaw[env_ids] = 0.0

        to_goal = self._goal_e[env_ids, None, :2] - self.enemy_pos[env_ids, :, :2]
        self._enemy_heading[env_ids] = torch.atan2(
            to_goal[..., 1], to_goal[..., 0]
        )
        self._external_evader_velocity_actions[env_ids] = 0.0
        self._enemy_velocity_actions[env_ids] = 0.0
        self._last_enemy_velocity_actions[env_ids] = 0.0
        self._evader_rewards[env_ids] = 0.0
        self._enemy_dynamics_failure[env_ids] = False
        self._enemy_recoverable_failure_ignored[env_ids] = False
        self._evader_prev_position[env_ids] = self.enemy_pos[env_ids]
        self._evader_goal_reached_step[env_ids] = False
        self._evader_prev_goal_distance[env_ids] = torch.linalg.norm(
            to_goal, dim=-1
        )
        self._evader_policy_router.reset(env_ids)

        if hasattr(self, "extras") and isinstance(self.extras, dict):
            log_dict = self.extras.setdefault("log", {})
            observed = self._evader_policy_router.sampler.observed_probabilities(
                self._evader_policy_router.strategy_ids
            )
            for strategy_id, expected, actual in zip(
                self._evader_policy_router.strategy_ids,
                self._evader_policy_router.probabilities,
                observed,
            ):
                log_dict[f"PSRO/Sampling/Expected/{strategy_id}"] = torch.tensor(
                    float(expected), device=self.device, dtype=self.fr_pos.dtype
                )
                log_dict[f"PSRO/Sampling/Observed/{strategy_id}"] = torch.tensor(
                    float(actual), device=self.device, dtype=self.fr_pos.dtype
                )


gym.register(
    id="PSRO-Swarm-Interception",
    entry_point=PSROSwarmInterceptionEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": PSROSwarmInterceptionCfg,
        "skrl_ippo_cfg_entry_point": (
            f"{agents.__name__}:swarm_interception_assignment.yaml"
        ),
    },
)
