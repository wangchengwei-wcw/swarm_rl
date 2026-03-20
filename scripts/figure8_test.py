"""
Figure-8 (lemniscate) trajectory tracking test for the quadcopter controller.

Usage (from repo root):
    python3 scripts/figure8_test.py --drone crazyflie/dji

The script spins up a minimal Isaac Lab environment with a single Crazyflie,
feeds analytic figure-8 reference trajectories to the Controller, logs all
signals, then prints metrics and saves plots to scripts/figure8_results/.

Isaac Lab API calls that you may need to adapt are marked with:
    # [ISAAC API] ...
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# ── Isaac Lab bootstrap ──────────────────────────────────────────────────────
# [ISAAC API] Adjust the path if your IsaacLab install lives elsewhere.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ── 频率常量（模块级，供 cfg 类和运行循环共用）────────────────────────────────
_PHYSICS_FREQ    = 200.0
_ACTION_FREQ     = 100.0
_CONTROL_FREQ    = 100.0
_GUI_FREQ        = 50.0
_DECIMATION      = math.ceil(_PHYSICS_FREQ / _ACTION_FREQ)
_CTRL_DECIMATION = max(1, round(_PHYSICS_FREQ / _CONTROL_FREQ))
_RENDER_INTERVAL = int(_PHYSICS_FREQ // _GUI_FREQ)

# AppLauncher 必须在所有 isaaclab/omni/carb import 之前完成初始化
from isaaclab.app import AppLauncher

# Parse args before AppLauncher so Isaac can consume its own flags.
parser = argparse.ArgumentParser(description="Figure-8 controller test")
parser.add_argument("--radius",   type=float, default=1.5,  help="Figure-8 half-width (m)")
parser.add_argument("--period",   type=float, default=8.0,  help="One full figure-8 period (s)")
parser.add_argument("--duration", type=float, default=24.0, help="Total test duration (s)")
parser.add_argument("--altitude",  type=float, default=1.0,  help="Flight altitude (m)")
parser.add_argument("--dt",       type=float, default=0.005, help="Physics dt (s), must match sim")
parser.add_argument("--control_dt", type=float, default=0.01, help="Controller dt (s)")
parser.add_argument("--yaw_mode", choices=["fixed", "tangent"], default="tangent",
                    help="'fixed'=always face +x, 'tangent'=face velocity direction")
parser.add_argument("--drone",    choices=["crazyflie", "dji"], default="crazyflie")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── Project imports (after Isaac bootstrap) ──────────────────────────────────
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_inv, quat_apply

from envs.quadcopter import CRAZYFLIE_CFG, DJI_FPV_CFG
from utils.controller import Controller
from isaaclab.markers import VisualizationMarkers
try:
    from isaaclab.markers import SPHERE_MARKER_CFG
    _HAS_SPHERE_CFG = True
except ImportError:
    _HAS_SPHERE_CFG = False


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  Analytic figure-8 reference
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Figure8Params:
    radius: float = 1.5    # half-width a (m)
    period: float = 8.0    # T (s)
    height: float = 1.0    # z (m)
    yaw_mode: str = "tangent"  # "fixed" | "tangent"


def generate_figure8_reference(t: float, p: Figure8Params) -> dict:
    """
    Lemniscate of Bernoulli in the horizontal plane:
        x(t) = a * sin(ω t)
        y(t) = a * sin(ω t) * cos(ω t)  =  (a/2) * sin(2ω t)
        z(t) = h  (constant)

    Returns a dict with keys:
        pos [3], vel [3], acc [3], jerk [3], yaw (scalar), yaw_dot (scalar)
    All in world frame (z-up).
    """
    a = p.radius
    w = 2.0 * math.pi / p.period   # ω

    # position
    x  =  a * math.sin(w * t)
    y  =  0.5 * a * math.sin(2.0 * w * t)
    z  =  p.height

    # velocity  (dx/dt)
    vx =  a * w * math.cos(w * t)
    vy =  a * w * math.cos(2.0 * w * t)
    vz =  0.0

    # acceleration  (d²x/dt²)
    ax = -a * w**2 * math.sin(w * t)
    ay = -2.0 * a * w**2 * math.sin(2.0 * w * t)
    az =  0.0

    # jerk  (d³x/dt³)
    jx = -a * w**3 * math.cos(w * t)
    jy = -4.0 * a * w**3 * math.cos(2.0 * w * t)
    jz =  0.0

    # yaw
    if p.yaw_mode == "tangent":
        yaw     = math.atan2(vy, vx)
        # yaw_dot = d/dt atan2(vy, vx) = (vx*ay - vy*ax) / (vx²+vy²)
        denom   = vx**2 + vy**2
        yaw_dot = (vx * ay - vy * ax) / (denom + 1e-6)
    else:
        yaw     = 0.0
        yaw_dot = 0.0

    return dict(
        pos     = torch.tensor([x,  y,  z],  dtype=torch.float32),
        vel     = torch.tensor([vx, vy, vz], dtype=torch.float32),
        acc     = torch.tensor([ax, ay, az], dtype=torch.float32),
        jerk    = torch.tensor([jx, jy, jz], dtype=torch.float32),
        yaw     = float(yaw),
        yaw_dot = float(yaw_dot),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  Minimal Isaac Lab environment
# ═══════════════════════════════════════════════════════════════════════════════

@configclass
class Figure8EnvCfg(DirectRLEnvCfg):
    viewer = ViewerCfg(eye=(0.0, -6.0, 4.0), lookat=(0.0, 0.0, 1.0))

    episode_length_s  = 120.0
    decimation        = _DECIMATION

    observation_space = 13
    state_space       = 0
    action_space      = 14

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / _PHYSICS_FREQ,
        render_interval=_RENDER_INTERVAL,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=True)

    # [ISAAC API] swap to DJI_FPV_CFG if needed
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")


class Figure8Env(DirectRLEnv):
    cfg: Figure8EnvCfg

    def __init__(self, cfg: Figure8EnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # [ISAAC API] body_id for force/torque application
        self.body_id = self.robot.find_bodies("body")[0]
        print(f"[INIT] body_id={self.body_id}  body_names={self.robot.find_bodies('body')[1]}")

        # [ISAAC API] mass and inertia from PhysX
        self.robot_mass    = self.robot.root_physx_view.get_masses()[0, 0]
        self.robot_inertia = self.robot.root_physx_view.get_inertias()[0, 0].to(self.device)  # shape [9]
        self.gravity       = torch.tensor(self.sim.cfg.gravity, device=self.device, dtype=torch.float32)
        self.control_decimation = _CTRL_DECIMATION
        print(f"[INIT] mass={float(self.robot_mass):.5f} kg  hover_thrust={float(self.robot_mass)*9.81:.4f} N")
        print(f"[INIT] inertia={self.robot_inertia.tolist()}")

        self.controller = Controller(
            1.0 / _CONTROL_FREQ,
            self.gravity,
            self.robot_mass.to(self.device),
            self.robot_inertia.to(self.device),
            self.num_envs,
        )
        self.control_counter = 0

        # Cached controller outputs (initialised to hover)
        hover_thrust = float(self.robot_mass) * float(self.gravity.norm())
        self._thrust_vec = torch.zeros(self.num_envs, 3, device=self.device)
        self._thrust_vec[:, 2] = hover_thrust
        self._torque = torch.zeros(self.num_envs, 3, device=self.device)

        # Public outputs for logging
        self.thrust_desired  = torch.zeros(self.num_envs, device=self.device)
        self.torque_desired  = torch.zeros(self.num_envs, 3, device=self.device)
        self.q_desired       = torch.zeros(self.num_envs, 4, device=self.device)
        self.w_desired       = torch.zeros(self.num_envs, 3, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # 期望轨迹（蓝色小球）和实际轨迹（红色小球）可视化
        if _HAS_SPHERE_CFG:
            d_cfg = SPHERE_MARKER_CFG.copy()
            d_cfg.markers["sphere"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 1.0))
            d_cfg.markers["sphere"].radius = 0.02
            d_cfg.prim_path = "/Visuals/fig8_desired"
            self._marker_desired = VisualizationMarkers(d_cfg)

            r_cfg = SPHERE_MARKER_CFG.copy()
            r_cfg.markers["sphere"].visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.1))
            r_cfg.markers["sphere"].radius = 0.005
            r_cfg.prim_path = "/Visuals/fig8_actual"
            self._marker_actual = VisualizationMarkers(r_cfg)
        else:
            self._marker_desired = None
            self._marker_actual = None
        # 预先生成一圈完整的期望轨迹点（静态显示）
        self._draw_static_figure8()

    def _draw_static_figure8(self):
        """在场景里预绘制一圈完整的期望八字轨迹（蓝色静态点）。"""
        p = Figure8Params(radius=args.radius, period=args.period, height=args.altitude)
        self._fig8_static_drawn = False
        self._fig8_params = p

    def _draw_static_figure8_deferred(self):
        """第一次 reset 后调用，此时 terrain.env_origins 已就绪。"""
        if self._fig8_static_drawn or self._marker_desired is None:
            return
        origin = self.terrain.env_origins[0]  # [3]
        n = 120
        p = self._fig8_params
        pts = []
        for i in range(n + 1):
            t = p.period * i / n
            ref = generate_figure8_reference(t, p)
            pts.append(ref["pos"] + origin.cpu())
        positions = torch.stack(pts, dim=0).to(self.device)  # [n+1, 3]
        indices = torch.zeros(n + 1, dtype=torch.long, device=self.device)
        self._marker_desired.visualize(positions, marker_indices=indices)
        self._fig8_static_drawn = True

    def _update_actual_marker(self, pos_world: torch.Tensor):
        """每步调用，用红色小球标记实际位置（单点滚动）。"""
        if self._marker_actual is None:
            return
        self._marker_actual.visualize(pos_world.unsqueeze(0), marker_indices=torch.zeros(1, dtype=torch.long, device=self.device))

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone()

    def _apply_action(self):
        if self.control_counter % self.control_decimation == 0:
            # [ISAAC API] root_state_w: [N, 13] = pos(3)+quat(4)+linvel(3)+angvel(3)
            state = self.robot.data.root_state_w
            _, thrust, q_des, w_des, torque = self.controller.get_control(state, self.actions)

            self.thrust_desired = thrust
            self.torque_desired = torque
            self.q_desired      = q_des
            self.w_desired      = w_des

            self._thrust_vec = torch.zeros(self.num_envs, 3, device=self.device)
            self._thrust_vec[:, 2] = thrust
            self._torque = torque

        self.control_counter += 1

        # [ISAAC API] apply force+torque to drone body
        self.robot.set_external_force_and_torque(
            self._thrust_vec.unsqueeze(1),
            self._torque.unsqueeze(1),
            body_ids=self.body_id,
        )

    def _get_dones(self):
        # Never terminate during the test
        false = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return false, false

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = torch.zeros_like(self.robot.data.default_joint_vel[env_ids])  # 清零转速避免初始陀螺力矩
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        # xy 加 env_origin 偏移，z 直接设为 origin_z + altitude
        default_root_state[:, 0] = self.terrain.env_origins[env_ids, 0]
        default_root_state[:, 1] = self.terrain.env_origins[env_ids, 1]
        default_root_state[:, 2] = self.terrain.env_origins[env_ids, 2] + args.altitude
        # 线速度/角速度清零，避免初始冲量
        default_root_state[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        self.controller.reset(env_ids)

    def _get_observations(self):
        return {"policy": self.robot.data.root_state_w.clone()}


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Main test loop
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Logs:
    t:            list = field(default_factory=list)
    pos_actual:   list = field(default_factory=list)
    vel_actual:   list = field(default_factory=list)
    quat_actual:  list = field(default_factory=list)
    angvel_actual:list = field(default_factory=list)
    pos_desired:  list = field(default_factory=list)
    vel_desired:  list = field(default_factory=list)
    acc_desired:  list = field(default_factory=list)
    yaw_desired:  list = field(default_factory=list)
    thrust:       list = field(default_factory=list)
    torque:       list = field(default_factory=list)
    q_desired:    list = field(default_factory=list)
    w_desired:    list = field(default_factory=list)


def run_figure8_test(env: Figure8Env, fig8: Figure8Params, duration: float) -> Logs:
    logs = Logs()
    physics_dt = 1.0 / _PHYSICS_FREQ
    action_dt  = physics_dt * _DECIMATION

    # Reset to hover at figure-8 start
    obs, _ = env.reset()

    # 延迟绘制静态八字轨迹（reset 后 terrain.env_origins 才就绪）
    env._draw_static_figure8_deferred()

    # 取实际 spawn 原点，悬停目标要加上这个偏移
    origin = env.terrain.env_origins[0].to(env.device)  # [3]
    hover_pos = origin.clone()
    hover_pos[2] = origin[2] + fig8.height

    # Warm-up: hover for 2 s so the drone stabilises before the trajectory starts
    warmup_steps = int(2.0 / action_dt)
    hover_action = torch.zeros(1, 14, device=env.device)
    hover_action[0, 0:3] = hover_pos
    hover_action[0, 12]  = 0.0   # yaw = 0
    for _ in range(warmup_steps):
        env.step(hover_action)

    total_steps = int(duration / action_dt)
    sim_t = 0.0

    for step in range(total_steps):
        ref = generate_figure8_reference(sim_t, fig8)

        # 期望位置加上 env origin 偏移，使轨迹以 spawn 点为中心
        ref_pos_world = ref["pos"].to(env.device) + origin

        action = torch.zeros(1, 14, device=env.device)
        action[0, 0:3]  = ref_pos_world
        action[0, 3:6]  = ref["vel"].to(env.device)
        action[0, 6:9]  = ref["acc"].to(env.device)
        action[0, 9:12] = ref["jerk"].to(env.device)
        action[0, 12]   = ref["yaw"]
        action[0, 13]   = ref["yaw_dot"]

        obs, _, _, _, _ = env.step(action)

        # [ISAAC API] read state from root_state_w
        state = env.robot.data.root_state_w[0]
        pos   = state[0:3].cpu()
        quat  = state[3:7].cpu()   # w, x, y, z
        vel   = state[7:10].cpu()
        angv  = state[10:13].cpu()

        # 实时更新实际位置红色 marker
        env._update_actual_marker(state[0:3])

        logs.t.append(sim_t)
        logs.pos_actual.append(pos.numpy())
        logs.vel_actual.append(vel.numpy())
        logs.quat_actual.append(quat.numpy())
        logs.angvel_actual.append(angv.numpy())
        logs.pos_desired.append(ref_pos_world.cpu().numpy())
        logs.vel_desired.append(ref["vel"].numpy())
        logs.acc_desired.append(ref["acc"].numpy())
        logs.yaw_desired.append(ref["yaw"])
        logs.thrust.append(float(env.thrust_desired[0].cpu()))
        logs.torque.append(env.torque_desired[0].cpu().numpy())
        logs.q_desired.append(env.q_desired[0].cpu().numpy())
        logs.w_desired.append(env.w_desired[0].cpu().numpy())

        sim_t += action_dt

    return logs


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def quat_to_yaw(q: np.ndarray) -> float:
    """Extract yaw from quaternion [w, x, y, z] (z-up, Isaac convention)."""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compute_metrics(logs: Logs) -> dict:
    pos_a = np.array(logs.pos_actual)    # [T, 3]
    pos_d = np.array(logs.pos_desired)
    vel_a = np.array(logs.vel_actual)
    vel_d = np.array(logs.vel_desired)
    thrust = np.array(logs.thrust)       # [T]
    torque = np.array(logs.torque)       # [T, 3]
    quat_a = np.array(logs.quat_actual)  # [T, 4]
    yaw_d  = np.array(logs.yaw_desired)  # [T]

    pos_err  = np.linalg.norm(pos_a - pos_d, axis=1)   # [T]
    vel_err  = np.linalg.norm(vel_a - vel_d, axis=1)

    yaw_a    = np.array([quat_to_yaw(q) for q in quat_a])
    yaw_err  = np.abs(np.arctan2(np.sin(yaw_a - yaw_d), np.cos(yaw_a - yaw_d)))

    # Smoothness: mean |Δu| per step
    thrust_smooth = float(np.mean(np.abs(np.diff(thrust))))
    torque_smooth = float(np.mean(np.linalg.norm(np.diff(torque, axis=0), axis=1)))

    # Completion rate: fraction of steps where pos error < 0.5 m
    completion_rate = float(np.mean(pos_err < 0.5))

    return dict(
        pos_rmse         = float(np.sqrt(np.mean(pos_err**2))),
        pos_max_err      = float(np.max(pos_err)),
        vel_rmse         = float(np.sqrt(np.mean(vel_err**2))),
        yaw_rmse_deg     = float(np.degrees(np.sqrt(np.mean(yaw_err**2)))),
        completion_rate  = completion_rate,
        thrust_smoothness= thrust_smooth,
        torque_smoothness= torque_smooth,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_results(logs: Logs, metrics: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    t       = np.array(logs.t)
    pos_a   = np.array(logs.pos_actual)
    pos_d   = np.array(logs.pos_desired)
    vel_a   = np.array(logs.vel_actual)
    vel_d   = np.array(logs.vel_desired)
    thrust  = np.array(logs.thrust)
    torque  = np.array(logs.torque)
    quat_a  = np.array(logs.quat_actual)
    yaw_d   = np.array(logs.yaw_desired)
    yaw_a   = np.array([quat_to_yaw(q) for q in quat_a])
    pos_err = np.linalg.norm(pos_a - pos_d, axis=1)

    # ── (a) XY trajectory ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(pos_d[:, 0], pos_d[:, 1], "b--", lw=1.5, label="desired")
    ax.plot(pos_a[:, 0], pos_a[:, 1], "r-",  lw=1.0, label="actual")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("XY Trajectory"); ax.legend(); ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "xy_trajectory.png"), dpi=150)
    plt.close(fig)

    # ── (b) x, y, z vs time ──────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    labels = ["x", "y", "z"]
    for i, (ax, lbl) in enumerate(zip(axes, labels)):
        ax.plot(t, pos_d[:, i], "b--", lw=1.2, label="desired")
        ax.plot(t, pos_a[:, i], "r-",  lw=0.8, label="actual")
        ax.set_ylabel(f"{lbl} (m)"); ax.legend(loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Position vs Time"); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "position_time.png"), dpi=150)
    plt.close(fig)

    # ── (c) yaw vs time ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, np.degrees(yaw_d), "b--", lw=1.2, label="desired")
    ax.plot(t, np.degrees(yaw_a), "r-",  lw=0.8, label="actual")
    ax.set_xlabel("time (s)"); ax.set_ylabel("yaw (deg)")
    ax.set_title("Yaw vs Time"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "yaw_time.png"), dpi=150)
    plt.close(fig)

    # ── (d) thrust & torque vs time ──────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, thrust, "k-", lw=0.8)
    axes[0].set_ylabel("thrust (N)"); axes[0].set_title("Thrust")
    torque_labels = ["τx", "τy", "τz"]
    for i, lbl in enumerate(torque_labels):
        axes[1].plot(t, torque[:, i], lw=0.8, label=lbl)
    axes[1].set_ylabel("torque (N·m)"); axes[1].set_xlabel("time (s)")
    axes[1].set_title("Torque"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "control_inputs.png"), dpi=150)
    plt.close(fig)

    # ── (e) position error norm vs time ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, pos_err, "m-", lw=0.8)
    ax.axhline(metrics["pos_rmse"], color="r", ls="--", lw=1.2, label=f"RMSE={metrics['pos_rmse']:.3f}m")
    ax.set_xlabel("time (s)"); ax.set_ylabel("‖pos error‖ (m)")
    ax.set_title("Position Error Norm"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pos_error.png"), dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to: {out_dir}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    fig8 = Figure8Params(
        radius   = args.radius,
        period   = args.period,
        height   = args.altitude,
        yaw_mode = args.yaw_mode,
    )

    # Build env config
    cfg = Figure8EnvCfg()
    cfg.sim.dt = args.dt
    if args.drone == "dji":
        cfg.robot = DJI_FPV_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    else:
        cfg.robot = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    env = Figure8Env(cfg)

    print(f"\n=== Figure-8 test: radius={fig8.radius}m  period={fig8.period}s  "
          f"duration={args.duration}s  yaw={fig8.yaw_mode}  drone={args.drone} ===\n")

    logs = run_figure8_test(env, fig8, duration=args.duration)
    env.close()

    metrics = compute_metrics(logs)

    print("─" * 50)
    print("  METRICS")
    print("─" * 50)
    print(f"  Position RMSE          : {metrics['pos_rmse']:.4f} m")
    print(f"  Max position error     : {metrics['pos_max_err']:.4f} m")
    print(f"  Velocity RMSE          : {metrics['vel_rmse']:.4f} m/s")
    print(f"  Yaw RMSE               : {metrics['yaw_rmse_deg']:.2f} deg")
    print(f"  Completion rate (<0.5m): {metrics['completion_rate']*100:.1f} %")
    print(f"  Thrust smoothness      : {metrics['thrust_smoothness']:.5f} N/step")
    print(f"  Torque smoothness      : {metrics['torque_smoothness']:.5f} N·m/step")
    print("─" * 50)

    out_dir = str(Path(__file__).parent / "figure8_results")
    plot_results(logs, metrics, out_dir)

    simulation_app.close()


if __name__ == "__main__":
    main()
